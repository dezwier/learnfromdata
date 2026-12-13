#!/usr/bin/env python3
"""Build the 3D model of The Brain (meshes.bin + meshes.json) from FreeSurfer's fsaverage template.

Cortex: the fsaverage6 pial surface (40,962 points a half) with the Desikan-Killiany area of every point
and how deep it lies in a fold.
Deep parts, cerebellum, brainstem, ventricles: surfaces around the labels of fsaverage's aseg.mgz.
Everything is in fsaverage surface coordinates, millimetres: x to the right, y to the front, z up.

    pip install numpy scipy nibabel nilearn mne scikit-image pyfqmr
    python3 build_meshes.py [folder to keep the downloaded template in]

The template is about 760 MB and is not kept in the repo.
"""
import json
import sys
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pyfqmr
from nilearn import datasets, surface
from scipy import ndimage
from skimage import measure

HERE = Path(__file__).resolve().parent
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".cache" / "learnfromdata" / "brain"
SCALE = 256  # stored as int16 = mm * SCALE (the brain fits in +-110 mm)

# id -> (aseg labels left, right) for paired parts
PAIRED = {
    "thalamus": ([10], [49]),
    "caudate": ([11], [50]),
    "putamen": ([12], [51]),
    "pallidum": ([13], [52]),
    "hippocampus": ([17], [53]),
    "amygdala": ([18], [54]),
    "accumbens": ([26], [58]),
    "ventraldc": ([28], [60]),
    "cerebellum": ([7, 8], [46, 47]),
    "ventricle": ([4, 5], [43, 44]),
}
MIDLINE = {
    "callosum": [251, 252, 253, 254, 255],
    "ventricle3": [14],
    "ventricle4": [15],
    "chiasm": [85],
}
BRAINSTEM = 16


def surface_of(mask, affine, faces_target, sigma=0.9):
    """A smooth, thinned surface around a voxel mask, in millimetres."""
    pad = np.pad(mask.astype(np.float32), 3)
    vol = ndimage.gaussian_filter(pad, sigma)
    v, f, _, _ = measure.marching_cubes(vol, 0.5)
    v = v - 3
    v = nib.affines.apply_affine(affine, v)
    if np.linalg.det(affine[:3, :3]) > 0:
        f = f[:, ::-1]
    if len(f) > faces_target:
        s = pyfqmr.Simplify()
        s.setMesh(v, f)
        s.simplify_mesh(target_count=faces_target, aggressiveness=5, preserve_border=True, verbose=False)
        v, f, _ = s.getMesh()
    # outward winding: positive signed volume
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        f = f[:, ::-1]
    return v.astype(np.float32), f.astype(np.uint32)


def faces_for(mask):
    return int(np.clip(mask.sum() * 0.9, 1200, 14000))


def split_brainstem(mask, affine):
    """Midbrain, pons, medulla: cut where the front of the stem steps forward into the pontine bulge.

    Going down the brainstem, its front edge jumps forward where the pons begins and falls back
    where the medulla begins. Per horizontal slice we take the front edge, and cut at the steepest
    step above and below the bulge.
    """
    idx = np.argwhere(mask)
    mm = nib.affines.apply_affine(affine, idx)
    zs = np.round(mm[:, 2]).astype(int)
    z_list = [z for z in range(zs.min(), zs.max() + 1) if (zs == z).sum() > 20]
    front = ndimage.gaussian_filter1d(np.array([mm[zs == z][:, 1].max() for z in z_list]), 1.0)
    peak = int(np.argmax(front))
    step = 4
    down = [front[i + step] - front[i] for i in range(0, peak - step)]          # rising into the bulge from below
    up = [front[i] - front[i + step] for i in range(peak, len(front) - step)]   # falling back above it
    z_lo = z_list[int(np.argmax(down)) + step // 2]
    z_hi = z_list[peak + int(np.argmax(up)) + step // 2]
    print(f"  brainstem z {z_list[0]}..{z_list[-1]}, pons bulge at {z_list[peak]}, cuts at {z_lo} and {z_hi}")
    parts = {}
    for name, keep in (("medulla", zs < z_lo), ("pons", (zs >= z_lo) & (zs <= z_hi)), ("midbrain", zs > z_hi)):
        m = np.zeros_like(mask)
        sel = idx[keep]
        m[sel[:, 0], sel[:, 1], sel[:, 2]] = True
        parts[name] = m
    return parts


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    subject = Path(mne.datasets.fetch_fsaverage(subjects_dir=CACHE, verbose=False))
    fs6 = datasets.fetch_surf_fsaverage("fsaverage6", data_dir=str(CACHE))

    meshes, blobs, offset = [], [], 0

    def add(mesh_id, side, kind, v, f, labels=None, sulc=None):
        nonlocal offset
        entry = {"id": mesh_id, "side": side, "kind": kind, "nv": len(v), "nf": len(f),
                 "centroid": [round(float(x), 1) for x in v.mean(0)],
                 "min": [round(float(x), 1) for x in v.min(0)], "max": [round(float(x), 1) for x in v.max(0)]}
        parts = [("vOff", np.round(v * SCALE).astype("<i2")),
                 ("fOff", f.astype("<u4" if len(v) > 65535 else "<u2"))]
        if labels is not None:
            parts.append(("lOff", labels.astype(np.uint8)))
        if sulc is not None:
            parts.append(("sOff", sulc.astype(np.uint8)))
        for key, arr in parts:
            raw = arr.tobytes()
            entry[key] = offset
            blobs.append(raw)
            offset += len(raw)
            if offset % 4:  # keep every block 4-byte aligned for typed arrays
                blobs.append(b"\0" * (4 - offset % 4))
                offset += 4 - offset % 4
        meshes.append(entry)
        print(f"  {mesh_id:11s} {side} {len(v):6d} points {len(f):6d} faces, centre {entry['centroid']}")

    print("cortex")
    names = None
    for side, hemi in (("L", "left"), ("R", "right")):
        v, f = surface.load_surf_mesh(fs6[f"pial_{hemi}"])
        lab, _, lab_names = nib.freesurfer.read_annot(subject / "label" / f"{hemi[0]}h.aparc.annot")
        names = [n.decode() for n in lab_names]
        lab = lab[: len(v)].copy()
        lab[lab < 0] = 0
        # how deep each point lies in a fold (0 on the crown of a gyrus, 255 at the bottom of a sulcus): shading
        depth = nib.freesurfer.read_morph_data(subject / "surf" / f"{hemi[0]}h.sulc")[: len(v)]
        depth = np.clip((depth + 0.6) / 2.0, 0, 1) * 255
        add("cortex", side, "cortex", np.asarray(v, np.float32), np.asarray(f, np.uint32), lab, depth)

    print("deep")
    aseg = nib.load(subject / "mri" / "aseg.mgz")
    seg = np.asarray(aseg.dataobj).astype(np.int16)
    tkr = aseg.header.get_vox2ras_tkr()
    for mesh_id, (left, right) in PAIRED.items():
        for side, labs in (("L", left), ("R", right)):
            mask = np.isin(seg, labs)
            add(mesh_id, side, "deep", *surface_of(mask, tkr, faces_for(mask)))
    for mesh_id, labs in MIDLINE.items():
        mask = np.isin(seg, labs)
        add(mesh_id, "M", "deep", *surface_of(mask, tkr, faces_for(mask), sigma=0.7))
    for mesh_id, mask in split_brainstem(seg == BRAINSTEM, tkr).items():
        add(mesh_id, "M", "deep", *surface_of(mask, tkr, faces_for(mask)))

    (HERE / "meshes.bin").write_bytes(b"".join(blobs))
    (HERE / "meshes.json").write_text(json.dumps({"scale": SCALE, "labels": names, "meshes": meshes}, separators=(",", ":")))
    print(f"meshes.bin {offset / 1e6:.2f} MB, {len(meshes)} meshes")


if __name__ == "__main__":
    main()
