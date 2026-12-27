"""Regression for #8: exported cards should have no intermediate ring caps."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from hairdeck.cards.mesh import card_mesh_vf, card_uv
from hairdeck.infer.glb import cards_vf, hair_trimesh, write_glb
from hairdeck.vrm.prep import prep, prep_no_chains


def fixture():
    cards = []
    for n, offset, shape in ((3, 0.0, 0), (5, 0.04, 1), (8, -0.02, 0)):
        q = np.zeros((n, 8))
        q[:, 0] = offset
        q[:, 1] = np.linspace(0, 0.1, n)
        q[:, 3:6] = [0.015, 0.004, 1]
        cards.append((q, shape))
    fit = dict(s=1.0, w=0.15, t=[0, 0, 0], sx=1, sz=1, head_joint=[0, 0, 0])
    pred = [dict(joints=np.array([[0, 0, 0], [0, 0.05, 0], [0, 0.1, 0]]), stiffness=1.0)]
    return cards, fit, pred


class SurfaceTests(unittest.TestCase):
    def assert_surface(self, vertices, faces, cards):
        off = 0
        for seq, _ in cards:
            n = len(seq)
            f = faces[(faces[:, 0] >= off) & (faces[:, 0] < off + 4*n)] - off
            rings = f // 4
            caps = rings[(rings == rings[:, :1]).all(axis=1), 0]
            self.assertEqual(len(f), 4 + 8*(n-1))
            self.assertEqual(sorted(caps.tolist()), [0, 0, n-1, n-1])
            mesh = trimesh.Trimesh(vertices[off:off+4*n], f, process=False)
            self.assertTrue(mesh.is_watertight)
            off += 4*n

    def test_legacy_sampling_topology_is_unchanged(self):
        cards, _, _ = fixture()
        for (seq, sh), (v, f) in zip(cards, cards_vf(cards)):
            expected_v, expected_f = card_mesh_vf(seq, sh)
            np.testing.assert_allclose(v, expected_v, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(f, expected_f)
            self.assertEqual(len(f), 2 + 10*(len(seq)-1))

    def test_glb_export_has_only_surface_faces(self):
        cards, _, _ = fixture()
        hair = hair_trimesh(cards, [0.2, 0.1, 0.05])
        self.assert_surface(hair.vertices, hair.faces, cards)
        np.testing.assert_allclose(hair.visual.uv, np.concatenate([card_uv(seq) for seq, _ in cards]))
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / 'hair.glb')
            write_glb(path, hair)
            scene = trimesh.load(path, process=False, force='scene')
            mesh = scene.geometry['hair_cards']
            self.assert_surface(mesh.vertices, mesh.faces, cards)

    def test_vrm_prep_has_only_surface_faces(self):
        cards, fit, pred = fixture()
        rigid, _ = prep_no_chains(0, 'synthetic', cards, fit)
        rigged, _ = prep(0, 'synthetic', cards, pred, fit)
        for out in (rigid, rigged):
            with self.subTest(rigged=out is rigged):
                self.assert_surface(out['V'], out['F'], cards)
                np.testing.assert_allclose(out['UV'], np.concatenate([card_uv(seq) for seq, _ in cards]))
                np.testing.assert_array_equal(out['vcard'], np.repeat(np.arange(len(cards)), [4*len(seq) for seq, _ in cards]))
        self.assertTrue((rigid['vchain'] == -1).all())
        self.assertTrue((rigged['vchain'] >= 0).all())
        self.assertTrue((rigged['vw'] > 0).any())


if __name__ == '__main__':
    unittest.main()
