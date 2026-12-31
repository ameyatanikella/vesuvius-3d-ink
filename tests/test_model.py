"""Geometry, normal orientation and true network tests."""

import numpy as np
import pytest
import torch

from ink.center import Umbilicus, tile_center
from ink.direction import fibers, lines, orient, turn
from ink.geometry import Frame, basis, center_grid, pool, recover, structure
from ink.predict import (
    CropField,
    InkField,
    concentrate,
    normalize,
    predict_crop,
    raycast,
    read_view,
)
from ink.spec import HALO, STEP, SUPPORT
from ink.stream import encode
from ink.weights import load_readers

torch.set_num_threads(min(4, torch.get_num_threads()))


def pooled(ct):
    half = pool(torch.from_numpy(ct.astype("f"))[None])[0]
    return half, structure(half)


def test_geometry():
    z, y, x = np.ogrid[:256, :256, :256]
    # Curved layers whose exact position is known everywhere.
    phase = x + z * 0.12 + y * 0.15 + 9 * np.sin((y + 0.5 * z) / 60)
    half, tensor = pooled((100 + 54 * np.cos(phase * 0.35)).astype("u1"))
    rotation = basis(tensor)
    assert rotation[0] @ np.array([0.12, 0.15, 1]) / np.linalg.norm([0.12, 0.15, 1]) > 0.98
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
    stacks = recover(half, tensor, rotation)
    # Each recovered surface follows one true layer. The refined stack is within a voxel or so.
    for f, tolerance in zip(stacks, (3.0, 1.2), strict=True):
        assert f.h.shape == (79, 65, 65)
        assert torch.all(torch.diff(f.h, dim=0) >= -1e-4)
        p = f.pos()[20:60, 12:53, 12:53]
        q = p[..., 2] + p[..., 0] * 0.12 + p[..., 1] * 0.15
        q += 9 * np.sin((p[..., 1] + 0.5 * p[..., 0]) / 60)
        assert np.std(q, axis=(1, 2)).max() < tolerance


def test_surfaces_stay_flat_outside_the_cube():
    # Flat layers across a corner, so that much of the window lies outside the cube.
    _, y, x = np.ogrid[:256, :256, :256]
    phase = (0.8 * y + 0.6 * x) * np.ones((256, 1, 1))
    half, tensor = pooled((100 + 54 * np.cos(phase * 0.35)).astype("u1"))
    for f in recover(half, tensor, basis(tensor)):
        p = f.pos()
        outside = ((p < 0) | (p > 255)).any(-1)
        assert outside.mean() > 0.1
        bend = f.h.numpy() - f.depth[:, None, None]
        assert np.abs(bend - np.median(bend)).max() < 5


def test_umbilicus(tmp_path):
    path = tmp_path / "centre.json"
    path.write_text(
        '{"control_points": [{"x": 30, "y": 10, "z": 200}, {"x": 10, "y": 20, "z": 100},'
        ' {"x": 14, "y": 24, "z": 100}]}'
    )
    u = Umbilicus.read(path)
    np.testing.assert_allclose(u.at(100), [22, 12])
    np.testing.assert_allclose(u.at(150), [16, 21])
    np.testing.assert_allclose(u.at(-5), u.at(100))
    np.testing.assert_allclose(u.at(9000), [10, 30])
    np.testing.assert_allclose(u.offset((200, 4, 40)), [6, -10])
    np.testing.assert_allclose(tile_center((1, 0, 2), (10, 0, 0)), [201.5, 63.5, 319.5])
    with pytest.raises(ValueError):
        Umbilicus(np.array([[1.0, np.nan, 2.0]]))


def papyrus(angle, written):
    """Flat sheets normal to x with crossed fibers. Lines of text run along the turned y axis."""
    z, y, x = np.meshgrid(*[np.arange(256.0) - 127.5] * 3, indexing="ij")
    c, s = np.cos(angle), np.sin(angle)
    down, along = c * z + s * y, c * y - s * z
    w = (x * written) % 28
    front = (w >= 7) & (w < 14)
    back = w < 7
    # Fibers along the lines vary only down the page, the others only along the line.
    texture = np.where(front, np.cos(down * 0.5), np.where(back, np.cos(along * 0.5), 0))
    return (40 + 90 * (front | back) + 30 * texture).astype("u1")


@pytest.mark.parametrize("degrees", [0, 25, -30, 70])
def test_fibers_give_text_direction_and_face(degrees):
    angle = np.radians(degrees)
    for written in (1, -1):
        half, tensor = pooled(papyrus(angle, written))
        rotation = basis(tensor)
        assert abs(rotation[0, 2]) > 0.999
        # Express the text direction in the crop's own axes.
        down = np.array([np.cos(angle), np.sin(angle), 0])
        truth = np.arctan2(rotation[2] @ down, rotation[1] @ down)
        axis_side = written * np.sign(rotation[0, 2])
        found, coherence, cue = fibers(half, tensor, rotation)
        assert coherence > 0.5
        assert abs(np.sin(2 * (found - truth))) < np.sin(np.radians(6))
        # The scroll centre lies on the written side, so face and direction both follow.
        score = orient(rotation[0], found, cue, (0.0, 900.0 * written))
        assert np.sign(score) == axis_side
        turned = lines(axis_side, found, cue)
        assert abs(np.sin(turned - truth)) < np.sin(np.radians(3))
        np.testing.assert_allclose(np.abs(turn(rotation, turned)[1] @ down), 1, atol=2e-3)
        # Without a centre the smaller turn is assumed, which is right below 45 degrees.
        score = orient(rotation[0], found, cue)
        assert (np.sign(score) == axis_side) == (abs(degrees) < 45)
        assert abs(lines(np.sign(score), found, cue)) <= np.pi / 4 + 1e-6


def test_centre_decides_the_face():
    axis = np.array([0.1, 0.6, -0.8])
    for cue in (-0.03, 0.03):
        # A clear centre decides, whatever the fibers suggest.
        assert orient(axis, 0.1, cue, (300.0, -900.0)) > 0
        assert orient(axis, 0.1, cue, (-300.0, 900.0)) < 0
        # Flipping the arbitrary sign of the axis flips the answer.
        a = orient(axis, 0.1, cue, (50.0, 20.0))
        assert np.isclose(a, -orient(-axis, 0.1, -cue, (50.0, 20.0)))
        # Fibers settle a sheet that points straight past the centre, or a missing centre.
        for offset in ((800.0, 600.0), (0.0, 0.0), None):
            assert np.sign(orient(axis, 0.1, cue, offset)) == np.sign(cue)
    # A faint cue is not enough to turn text on its side, a clear one is.
    assert lines(1, 0.1, -0.002) == 0.1
    assert np.isclose(lines(1, 0.1, -0.03), 0.1 - np.pi / 2)


def test_sampling():
    m = torch.arange(256).float()[:, None, None].expand(256, 256, 256)
    p = torch.tensor([[[[127.0, 0.0, 0.0]]]])
    n = torch.tensor([[[[1.0, 0.0, 0.0]]]])
    expected = torch.arange(119, 136, dtype=torch.float32)
    for sign in (1, -1):
        actual = raycast(m, p, n, sign).flatten()
        torch.testing.assert_close(actual, expected if sign == 1 else expected.flip(0))
    assert (normalize(torch.ones((3, 17, 32, 32))) == 0).all()


def test_concentration_and_depth():
    pr = torch.zeros((40, 32, 32))
    pr[20] = 0.90
    pr[22] = 0.56
    pr[25] = 0.90
    p = concentrate(pr, 6)
    assert p.shape == (40, 32, 32)
    assert p[20, 4, 4] > 0.999 and p[22, 4, 4] < 0.3
    assert p[25, 4, 4] > 0.999
    assert (p[24] == 0).all()
    d = center_grid(40, 6)
    q = center_grid(29, 8)
    f = Frame(
        np.full(3, 127.5, "f"),
        np.eye(3, dtype="f"),
        d,
        q,
        torch.tensor(d)[:, None, None].expand(-1, 29, 29).clone(),
    )
    field = InkField(f, 1, torch.from_numpy((d + 120) / 240)[:, None, None].expand(-1, 224, 224))
    sample = field.dense(4, sharp=False)
    assert sample.shape == (2, 52, 52, 52)
    assert np.all(sample[1] > 0)
    np.testing.assert_allclose(sample[0, :, 26, 26], (center_grid(52, 4) + 120) / 240, atol=1.0e-5)
    # A known peak on plane 20 is at +3. The signed shift moves it to +2 or +4.
    for sign in (-1, 1):
        isolated = pr.clone()
        isolated[21:] = 0
        a = InkField(f, sign, isolated).dense(2)[0, :, 52, 52]
        z = center_grid(104, 2)
        assert np.isclose((a * z).sum() / a.sum(), 3 - sign, atol=0.12)


def test_view_registration():
    # Any pointwise model must agree after flipping and mapping the two views back.
    x = torch.linspace(-2, 2, 80).reshape(2, 1, 1, 5, 8)

    def pointwise(v):
        return v[:, 0, 0]

    for positive in [True, False]:
        for rotated in [True, False]:
            torch.testing.assert_close(
                read_view(pointwise, x, positive, rotated), pointwise(x).sigmoid()
            )


def test_stacks_are_averaged_and_faces_compete():
    grid = center_grid(29, 8)

    def flat(layers, value):
        d = center_grid(layers, 6)
        h = torch.tensor(d)[:, None, None].expand(-1, 29, 29).clone()
        frame = Frame(np.full(3, 127.5, "f"), np.eye(3, dtype="f"), d, grid, h)
        return InkField(frame, 1, torch.full((layers, 224, 224), value))

    a, b = flat(40, 0.3), flat(39, 0.9)
    first, second = a.dense(4, sharp=False), b.dense(4, sharp=False)
    ink, weight = CropField(1.0, [[a, b]]).dense(4, sharp=False)
    np.testing.assert_allclose(weight, (first[1] + second[1]) / 2, rtol=1e-5)
    np.testing.assert_allclose(ink[20:32, 20:32, 20:32], 0.6, atol=0.02)
    assert ink.min() > 0.29 and ink.max() < 0.91
    # With two faces the stronger reading survives everywhere.
    both, weight = CropField(0.1, [[a, a], [b, b]]).dense(4, sharp=False)
    np.testing.assert_allclose(both, np.maximum(first[0], second[0]), rtol=1e-5)
    np.testing.assert_allclose(weight, (first[1] + second[1]) / 2, rtol=1e-5)


def test_stored_weights_cover_the_core_of_a_tile():
    d, grid = center_grid(39, 6), center_grid(33, 8)
    h = torch.tensor(d)[:, None, None].expand(-1, 33, 33).clone()
    core = (slice(HALO // 2, (HALO + STEP) // 2),) * 3
    # The second case is the tilt of a real crop of PHerc. 268. A few weights in the corners
    # of its margin are too small for half precision. Every scan voxel also has a core weight.
    tilted = [[0.734, -0.231, 0.639], [0.676, 0.151, -0.721], [0.07, 0.961, 0.267]]
    for axes, gaps in ((np.eye(3), False), (tilted, True)):
        frame = Frame(np.full(3, 127.5, "f"), np.array(axes, "f"), d, grid, h)
        stored = encode(InkField(frame, 1, torch.zeros(39, 256, 256)).dense(2))["weight"]
        assert stored.shape == (SUPPORT // 2,) * 3
        assert stored[core].min() > 0.05
        assert (stored == 0).any() == gaps


def test_weakly_scored_crops_are_read_from_both_faces():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()))

        def forward(self, x):
            return x[:, 0, 8] * self.scale

    nets = (Toy(), Toy())
    ct = papyrus(0.2, 1)
    # A sheet that faces the centre, one that runs straight at it, and no centre at all.
    for offset, faces in (((0.0, 900.0), 1), ((900.0, 0.0), 2), (None, 1)):
        field = predict_crop(nets, ct, 8, offset)
        assert len(field.faces) == faces
        assert field.faces[0][0].face == np.sign(field.score)
        assert [len(f.response) for f in field.faces[-1]] == [40, 39]
        ink, weight = field.dense(4)
        assert ink.shape == (52, 52, 52) and np.isfinite(ink).all() and (weight > 0).all()


def test_models():
    nets = load_readers("cpu")
    x = torch.randn(1, 1, 17, 64, 64, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        first, second = [net(x) for net in nets]
    for p in (first, second):
        assert p.shape == (1, 64, 64)
        assert torch.isfinite(p).all()
        assert p.std() > 0.01
    assert not torch.equal(first, second)
    with pytest.raises(ValueError):
        predict_crop(nets, np.empty((257, 256, 256), "u1"))
