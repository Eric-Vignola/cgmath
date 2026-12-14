"""
A resampler class for mesh-dependent data: morphs, skins, meshes, maps and UVs.

Usage example:
```python
from cgmath.geometry.resample import MeshDataResampler, ResampleMode
from cgmath.geometry import MeshData, MorphData

# stream data from USD prims (this can be from elsewhere)
src_mesh_data = MeshData.from_prim(src_mesh_prim)
src_uv_data = MeshData.from_prim(src_mesh_prim)[0]
dst_mesh_data = MeshData.from_prim(dst_mesh_prim)
dst_uv_data = MeshData.from_prim(dst_mesh_prim)[0]

# construct a resampler
resampler = MeshDataResampler(
    src_mesh_data, dst_mesh_data, src_uv=src_uv_data, dst_uv=dst_uv_data
)

# resample morph targets in UV space
src_target_data = MorphData.from_prim(src_target_prim)
dst_target_data = resampler.resample_morph_target(src_target_data, mode=ResampleMode.UV)
dst_target_data.to_prim(dst_target_prim)

# resample skin weights in UV space
src_skin_data = MorphData.from_prim(src_skin_prim)
dst_skin_data = resampler.resample_skin_weights(src_skin_data, mode=ResampleMode.UV)
dst_skin_data.to_prim(dst_skin_prim)

# build a UV set for the destination from the source UVs, projected in world
# space (closest point, or a ray along each destination vertex normal)
dst_uv_data = resampler.resample_uv(raycast=True)
```
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from cgmath.geometry._bilinear_surface import raycast as raycast_patches
from cgmath.geometry._bilinear_surface import sample as sample_patches
from cgmath.geometry._bilinear_surface import BilinearSampleData
from cgmath.geometry.map import GeomSubsetData, MapData
from cgmath.geometry.mesh import _require_no_ngons, _CURVED_SAMPLE_METHODS, MeshData, SampleMethod, UVData
from cgmath.geometry.morph_target import MorphData
from cgmath.geometry.robust_skinweights_transfer_bilinear import (
    robust_skinweights_transfer_bilinear,
    RobustBilinearSkinTransferOptions,
)
from cgmath.geometry.skin_weights import CompactSkinData, SkinData
from cgmath.geometry.utils.main import (
    bezier_evaluate,
    bezier_vectors,
    bilinear_vectors,
    compute_samples,
)


@dataclass
class SpatialSkinTransferOptions:
    max_influences: int = 4


@dataclass
class UVSkinTransferOptions:
    max_influences: int = 4


class ResampleMode(Enum):
    """
    Data resample modes.
    """

    # spatial resample (closest point)
    SPATIAL = SpatialSkinTransferOptions
    # UV space resample
    UV = UVSkinTransferOptions
    # resample using the robust transfer algorithm on bilinear patches
    ROBUST_BILINEAR = RobustBilinearSkinTransferOptions


def _check_raycast(mode: ResampleMode, raycast: bool) -> None:
    """Refuses raycast in UV mode, before anything is read or changed."""
    if raycast and mode == ResampleMode.UV:
        raise ValueError(
            "raycast needs ResampleMode.SPATIAL (or ROBUST_BILINEAR for skin "
            "weights): rays are cast in world space, not in UV space."
        )


def _check_flat_method(mode: ResampleMode, method: SampleMethod) -> None:
    """Refuses BEZIER and GREGORY in UV mode for skin weights and maps, before
    anything is read or changed."""
    if mode == ResampleMode.UV and method in _CURVED_SAMPLE_METHODS:
        raise ValueError(
            f"SampleMethod.{method.name} has no effect on skin weights or maps in "
            "UV mode: the UV lookup is flat, and a curved patch needs "
            "normals, which weights do not have, so it would equal "
            "BILINEAR. Use SampleMethod.BILINEAR, or ResampleMode.SPATIAL."
        )


def _curve_rows(mesh: MeshData, faces: np.ndarray) -> np.ndarray:
    """The normals the curved patches of ``mesh`` are built from, for samples
    on its ``faces``, one face a sample: its vertex normals, or, on a mesh
    holding hard edges, the 12 normals of each sample's face that fold the
    patches along them (as MeshData.sample builds them)."""
    normals = mesh._curve_normals()
    return normals if normals.ndim == 2 else normals[np.asarray(faces)]


def _normals_of(surface_normals: np.ndarray | None, faces: np.ndarray, vertices: np.ndarray | None = None):
    """``surface_normals`` (a normal a vertex, or 12 a face of patches folded
    along hard edges) as the source faces ``faces`` read them alone: the rows
    of those faces; a normal a vertex as it is, or those of ``vertices``
    where the faces' vertices are numbered afresh."""
    if surface_normals is None:
        return None
    if np.ndim(surface_normals) == 3:
        return surface_normals[faces]
    return surface_normals if vertices is None else surface_normals[vertices]


def _uv_neighbours(src: MeshData, src_uv: UVData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each source face's neighbours across an uncut edge: one two faces with
    UVs share, holding the same UV at each of its ends on both. Returns CSR
    arrays (offsets, neighbours): face f's are neighbours[offsets[f]:offsets[f + 1]],
    and the cut edges, (n, 4): the edge's two vertices, then its two faces."""
    face_count = src.face_count
    mapped     = np.flatnonzero(src_uv.counts > 0)
    counts     = np.asarray(src.counts, dtype=np.int64)[mapped]
    mesh_start = np.concatenate([[0], np.cumsum(src.counts)[:-1]])[mapped]
    uv_start   = np.concatenate([[0], np.cumsum(src_uv.counts)[:-1]])[mapped]
    total      = int(counts.sum())
    face       = np.repeat(mapped, counts)
    local      = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    following  = (local + 1) % np.repeat(counts, counts)
    a          = np.asarray(src.indices)[np.repeat(mesh_start, counts) + local]
    b          = np.asarray(src.indices)[np.repeat(mesh_start, counts) + following]
    ua         = np.asarray(src_uv.indices)[np.repeat(uv_start, counts) + local]
    ub         = np.asarray(src_uv.indices)[np.repeat(uv_start, counts) + following]

    # each edge by its ends, lower vertex first, with the UV each face holds there
    flip = a > b
    lo, hi   = np.where(flip, b, a), np.where(flip, a, b)
    ulo, uhi = np.where(flip, ub, ua), np.where(flip, ua, ub)
    order = np.lexsort((face, hi, lo))
    lo, hi, ulo, uhi, face = lo[order], hi[order], ulo[order], uhi[order], face[order]

    pair = np.flatnonzero((lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1]) & (face[1:] != face[:-1]))
    keep = (ulo[pair] == ulo[pair + 1]) & (uhi[pair] == uhi[pair + 1])
    one, two = face[pair[keep]], face[pair[keep] + 1]
    torn = pair[~keep]
    cuts = np.stack([lo[torn], hi[torn], face[torn], face[torn + 1]], axis=1).astype(np.int64)

    sources     = np.concatenate([one, two])
    targets     = np.concatenate([two, one])
    order       = np.argsort(sources, kind="stable")
    offsets     = np.zeros(face_count + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.bincount(sources, minlength=face_count))
    return offsets, targets[order].astype(np.int64), cuts


def _weld_uv_values(keys: np.ndarray, uvs: np.ndarray, atlas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """resample_uv's weld with split_cuts: one UV per (destination vertex,
    shell) in `keys` and value; corners of one whose UVs lie within a
    millionth of the atlas's extent (`atlas`, the source UVs) share one.

    Returns:
        (indices, points): each corner's UV index, and the UVs.
    """
    tolerance = 1e-6 * max(float(np.ptp(np.asarray(atlas), axis=0).max()), 1e-12)
    group     = np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1)
    rows, inverse = np.unique(np.column_stack([group.astype(np.float64), uvs]), axis=0, return_inverse=True)
    inverse  = inverse.reshape(-1)
    of_group = rows[:, 0].astype(np.int64)
    several  = np.flatnonzero(np.bincount(of_group) > 1)
    if not several.size:
        return inverse.astype(np.int32), rows[:, 1:].copy()

    # a (vertex, shell) read off a cut's sides holds a UV per side: values
    # within the tolerance of a kept one are that one (rows sort by group)
    same   = np.arange(len(rows))
    starts = np.searchsorted(of_group, several, side="left")
    ends   = np.searchsorted(of_group, several, side="right")
    for start, end in zip(starts, ends):
        kept: list[int] = []
        for row in range(start, end):
            for other in kept:
                if np.abs(rows[row, 1:] - rows[other, 1:]).max() <= tolerance:
                    same[row] = other
                    break
            else:
                kept.append(row)
    used, renumber = np.unique(same, return_inverse=True)
    return renumber.reshape(-1)[inverse].astype(np.int32), rows[used, 1:].copy()


class MeshDataResampler:
    """
    Resampler/transfer class for mesh-dependent data types.

    Supported types:
        * Morph Target
        * Skin Weights
        * Mesh
        * Geom Subset
        * Mesh Map
        * UV Set (spatial projection only, see resample_uv)
    """

    def __init__(
        self,
        src_mesh: MeshData,
        dst_mesh: MeshData,
        src_uv:   UVData   | None = None,
        dst_uv:   UVData   | None = None,
    ) -> None:
        """Initialize internal vars.

        Args:
            src_mesh: Source mesh data object.
            dst_mesh: Destination mesh data object.
            src_uv: Source UV data object, required in uv resample mode and
                by resample_uv() when it is not given a UV set.
            dst_uv: Destination UV data object, only required in uv resample mode.
        """
        # shared vars
        self._sample_cache: dict[tuple, BilinearSampleData] = {}
        self._src_mesh = src_mesh
        self._dst_mesh = dst_mesh
        self._src_uv   = src_uv
        self._dst_uv   = dst_uv

        # morph target resample vars
        self._buffer = np.zeros(self.src_mesh.points.shape)
        self._arange = np.arange(self.dst_mesh.point_count)
        self._posed  = None  # a copy of src_mesh, posed by each BEZIER morph

    # --- properties

    @property
    def spatial_sample_data(self) -> BilinearSampleData:
        """Cache and return a sample data object in world space (bilinear)."""
        return self.get_sample_data(ResampleMode.SPATIAL)

    @property
    def uv_sample_data(self) -> BilinearSampleData:
        """Cache and return a sample data object in UV space."""
        return self.get_sample_data(ResampleMode.UV)

    @property
    def src_mesh(self) -> MeshData:
        """Returns the source mesh data."""
        return self._src_mesh

    @property
    def dst_mesh(self) -> MeshData:
        """Returns the destination mesh data."""
        return self._dst_mesh

    @property
    def src_uv(self) -> UVData:
        """Returns the source uv data."""
        return self._src_uv

    @property
    def dst_uv(self) -> UVData:
        """Returns the destination uv data."""
        return self._dst_uv

    # --- helpers

    def get_sample_data(
        self,
        mode:         ResampleMode,
        method:       SampleMethod | str = SampleMethod.BILINEAR,
        raycast:      bool               = False,
        forward_only: bool               = False,
        twosided:     bool               = True,
    ) -> BilinearSampleData:
        """Returns a cached sample data object based on mode and method.

        In UV mode the lookup runs in flat UV space, where a BEZIER patch is
        the BILINEAR one: both methods share one lookup there.

        Args:
            mode: SPATIAL or UV.
            method: Surface fitting method -- BILINEAR, BEZIER or GREGORY.
            raycast: SPATIAL only. If True, each destination vertex casts a
                ray along its normal onto the source instead of taking its
                closest point; a ray that misses takes the closest point.
                Rays follow dst_mesh's stored normals when it has them (see
                resample_uv's use_mesh_normals), else its computed vertex
                normals.
            forward_only: Raycast only. If False, also cast backward and keep
                the closer hit.
            twosided: Raycast only. If False, back-face hits are rejected.

        Raises:
            ValueError: raycast in a mode other than SPATIAL.
        """
        method = SampleMethod(method)
        if raycast and mode != ResampleMode.SPATIAL:
            raise ValueError(
                f"raycast needs ResampleMode.SPATIAL, not {mode.name}: rays are cast in world space"
            )
        cache_key = (mode, SampleMethod.BILINEAR if mode == ResampleMode.UV else method)
        if raycast:
            cache_key += ("raycast", bool(forward_only), bool(twosided))
        if cache_key not in self._sample_cache:
            if raycast:
                self._sample_cache[cache_key] = self._raycast_sample_data(
                    method, forward_only, twosided
                )
            elif mode == ResampleMode.SPATIAL:
                self._sample_cache[cache_key] = self.src_mesh.sample(
                    self.dst_mesh, method=method
                )
            elif mode == ResampleMode.UV:
                if not self.src_uv or not self.dst_uv:
                    raise RuntimeError("UV data not supplied.")
                resample_uv = self.src_uv.sample(self.dst_uv)
                self._sample_cache[cache_key] = resample_uv.remap(
                    self.src_mesh, self.dst_mesh, self.dst_uv
                )
            else:
                raise ValueError(f"Unsupported resample mode: {mode}")
        return self._sample_cache[cache_key]

    def _get_ray_directions(
        self,
        use_mesh_normals: bool,
        angle_weighted:   bool,
        area_weighted:    bool,
    ) -> np.ndarray:
        """Returns one unit direction per destination vertex.

        Reads the stored dst_mesh.normals when asked to and they exist; with
        none stored and dst_mesh.hard_edges held, the normals derived between
        them (get_face_vertex_normals()), summed per vertex; else computes
        them with get_vertex_normals(). Never writes normals onto the mesh.

        Raises:
            ValueError: The stored normals fit neither the vertex count nor
                the face-vertex count, and carry no normal_indices; or
                dst_mesh holds normal_indices and no normals.
        """
        dst     = self.dst_mesh
        normals = dst.normals if use_mesh_normals else None

        if normals is None and use_mesh_normals and (dst.hard_edges is not None or dst.normal_indices is not None):
            # no normal stored: derived between the hard edges (normal_indices
            # with no normals are refused there)
            directions = np.zeros((dst.point_count, 3))
            np.add.at(directions, dst.indices, dst.get_face_vertex_normals())
        elif normals is None:
            directions = dst.get_vertex_normals(
                angle_weighted = angle_weighted,
                area_weighted  = area_weighted,
            )
        else:
            normals = np.asarray(normals, dtype=np.float64)
            if dst.normal_indices is not None:
                corner_normals = normals[dst.normal_indices]
            elif normals.shape[0] == dst.point_count:
                corner_normals = None
            elif normals.shape[0] == dst.indices.size:
                corner_normals = normals  # face-varying, not indexed
            else:
                raise ValueError(
                    f"dst_mesh.normals holds {normals.shape[0]} normals, which "
                    f"matches neither its {dst.point_count} vertices nor its "
                    f"{dst.indices.size} face-vertices, and it has no "
                    "normal_indices. Pass use_mesh_normals=False to compute them."
                )

            if corner_normals is None:
                directions = normals.copy()
            else:
                directions = np.zeros((dst.point_count, 3))
                np.add.at(directions, dst.indices, corner_normals)

        lengths               = np.linalg.norm(directions, axis=1, keepdims=True)
        lengths[lengths == 0] = 1.0
        return directions / lengths

    def _raycast_sample_data(
        self,
        method:       SampleMethod,
        forward_only: bool,
        twosided:     bool,
    ) -> BilinearSampleData:
        """Samples the source where each destination vertex's normal ray hits
        it; a ray that misses takes the closest point. See get_sample_data."""
        src, dst   = self.src_mesh, self.dst_mesh
        directions = self._get_ray_directions(True, True, True)
        hits = src.raycast(
            dst.points,
            directions,
            method       = method,
            forward_only = forward_only,
            twosided     = twosided,
        )

        sample = BilinearSampleData(
            projections = np.array(hits.projections, dtype=np.float64),
            distances   = np.array(hits.distances, dtype=np.float64),
            weights     = np.array(hits.weights, dtype=np.float64),
            indices     = np.array(hits.indices, dtype=np.int32),
            normals     = np.array(hits.normals, dtype=np.float64),
            occluded    = np.array(hits.occluded, dtype=np.bool_),
            uvs         = np.array(hits.uvs, dtype=np.float64),
            geometry    = np.array(hits.geometry, dtype=np.int32),
        )

        missed = ~np.asarray(hits.hit, dtype=bool)
        if np.any(missed):
            closest = src.sample(dst.points[missed], method=method)
            for field in (
                "projections", "distances", "weights", "indices",
                "normals", "occluded", "uvs", "geometry",
            ):
                getattr(sample, field)[missed] = getattr(closest, field)
        return sample

    def _bezier_morph_offsets(
        self, sample_data: BilinearSampleData, method: SampleMethod = SampleMethod.BEZIER
    ) -> np.ndarray:
        """Returns the posed source's PN-quad surface minus the rest source's,
        at every sample; ``method`` GREGORY reads both on their Gregory patches.

        self._buffer holds an offset for every source vertex. Both surfaces
        follow the normals MeshData.sample() builds the patches from for
        BEZIER, folded along the source's hard edges when it holds them, so
        a destination vertex on the rest source's curved surface lands on
        the posed source's. Neither mesh is modified.
        """
        src = self.src_mesh
        if self._posed is None:
            self._posed = src.copy()

        # a write of points drops the posed copy's face normals and angles
        posed        = self._posed
        posed.points = src.points + self._buffer

        geometry, uvs = sample_data.geometry, sample_data.uvs
        rest_normals  = _curve_rows(src, sample_data.indices)
        posed_normals = _curve_rows(posed, sample_data.indices)
        return bezier_evaluate(posed.points, posed_normals, geometry, uvs, method=method.value) - bezier_evaluate(
            src.points, rest_normals, geometry, uvs, method=method.value
        )

    def _project_onto_faces(
        self,
        points:          np.ndarray,
        faces:           np.ndarray,
        surface_normals: np.ndarray   | None = None,
        directions:      np.ndarray   | None = None,
        forward_only:    bool                = False,
        twosided:        bool                = True,
        method:          SampleMethod        = SampleMethod.BEZIER,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Projects points onto the given source faces.

        Takes the closest point when directions is None. Otherwise casts a ray
        per point, and a ray that misses takes the closest point instead.

        Args:
            surface_normals: None projects onto the flat faces (BILINEAR). The
                normals MeshData.sample() builds the source's PN-quad patches
                from (BEZIER): its vertex normals, or with hard edges the 12
                normals a face that fold the patches along them. The caller
                computes them once and passes them to every call.
            method: the curved kind the surface normals make, BEZIER or
                GREGORY; not read where surface_normals is None.

        Returns:
            (projections, weights, face indices): world space points on the
            source surface, (n, 4) corner weights, and source face indices,
            numbered over the whole source mesh.
        """
        src   = self.src_mesh
        faces = np.asarray(faces)
        whole = faces.size == src.face_count  # unique ids, so every face
        if whole:
            faces = np.arange(src.face_count)

        # src.geometry is as wide as its widest face; a subset holds no n-gon
        geometry = src.geometry if whole else src.geometry[faces][:, :4]

        # the closest point on a subset reads only the vertices its faces
        # hold: the sampler scans every vertex it is given, so the whole
        # source in every call would make a map of many shells cost shells x
        # source size in resample_uv
        face_points, face_geometry, face_normals = src.points, geometry, surface_normals
        if not whole:
            held = geometry >= 0
            used, inverse = np.unique(geometry[held], return_inverse=True)
            face_geometry       = np.full(geometry.shape, -1, dtype=geometry.dtype)
            face_geometry[held] = inverse.reshape(-1)
            face_points         = src.points[used]
            face_normals        = _normals_of(surface_normals, faces, used)

        def closest(query: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # the vertex match looks only at the vertices these faces hold,
            # so a subset answers from its own faces
            result = sample_patches(
                query, face_points, face_geometry, surface_normals=face_normals, method=method.value
            )
            return result.projections, result.weights, faces[result.indices]

        if directions is None:
            return closest(points)

        if whole:
            # the mesh method reuses the source's cached BVH
            hits = src.raycast(
                points,
                directions,
                method       = SampleMethod.BILINEAR if surface_normals is None else method,
                forward_only = forward_only,
                twosided     = twosided,
            )
        else:
            hits = raycast_patches(
                src.points,
                src.points,
                geometry,
                points,
                directions,
                surface_normals = _normals_of(surface_normals, faces),
                forward_only    = forward_only,
                twosided        = twosided,
                method          = method.value,
            )

        projections = np.array(hits.projections, dtype=np.float64)
        weights     = np.array(hits.weights, dtype=np.float64)
        indices     = np.where(hits.hit, faces[np.maximum(hits.indices, 0)], -1)

        missed = ~hits.hit
        if np.any(missed):
            projections[missed], weights[missed], indices[missed] = closest(points[missed])
        return projections, weights, indices

    # --- resample methods

    def resample_mesh(
        self,
        mesh_data:       MeshData     | None = None,
        mode:            ResampleMode        = ResampleMode.SPATIAL,
        method:          SampleMethod | str  = SampleMethod.BILINEAR,
        maintain_offset: bool                = False,
        orient_offset:   bool                = True,
        raycast:         bool                = False,
        forward_only:    bool                = False,
        twosided:        bool                = True,
    ):
        """Resamples mesh_data

        Args:
            mesh_data: Optional mesh data whose points are resampled onto the
                destination topology.  When *None*, ``self.src_mesh`` is used.
            mode: Data resample mode.
            method: Surface fitting method -- BILINEAR (flat patches), BEZIER
                (PN Quad bicubic Bezier patches for higher accuracy on curved
                surfaces) or GREGORY (Gregory patches on the same edge curves,
                with no crease between faces).  Affects both the closest-point projection and the
                offset-normal computation when *orient_offset* is True.
            maintain_offset: If True, preserve the signed distance between each
                destination vertex and its projection on the source surface
                along the surface normal.  This keeps the destination mesh at
                its original standoff distance after resampling.
            orient_offset: If True (and ``maintain_offset`` is also True),
                recompute the surface normal from *mesh_data* at each sample
                location and use it as the offset direction.  When False, the
                original source-mesh normal stored in *sample_data* is used.
            raycast: SPATIAL only. If True, each destination vertex finds its
                spot where a ray along its normal hits the source, instead of
                at its closest point; a ray that misses takes the closest
                point. See get_sample_data.
            forward_only: Raycast only. If False, also cast backward and keep
                the closer hit.
            twosided: Raycast only. If False, back-face hits are rejected.

        Returns:
            The resampled data object.

        Raises:
            ValueError: maintain_offset or raycast in UV mode.
        """
        method = SampleMethod(method)
        _check_raycast(mode, raycast)

        if maintain_offset and mode == ResampleMode.UV:
            # UV sample data carries 2-D projections and all-zero normals, so
            # the offset arithmetic below broadcasts (n,3) against (n,2) and
            # dies inside numpy. Even with matching shapes the zero normals
            # would make every offset 0, so there is nothing to fall back to.
            raise ValueError(
                "maintain_offset is not supported in UV mode: UV sample data "
                "has 2-D projections and no surface normals to offset along. "
                "Use ResampleMode.SPATIAL, or set maintain_offset=False."
            )

        resampled_mesh = self.dst_mesh.copy()
        sample_data = self.get_sample_data(
            mode, method, raycast=raycast, forward_only=forward_only, twosided=twosided
        )

        source         = mesh_data if mesh_data is not None else self.src_mesh
        source_normals = None

        if method in _CURVED_SAMPLE_METHODS:
            source_normals = _curve_rows(source, sample_data.indices)
            resampled_mesh.points = bezier_evaluate(
                source.points,
                source_normals,
                sample_data.geometry,
                sample_data.uvs,
                method = method.value,
            )
        else:
            resampled_mesh.points = sample_data(source.points)

        if maintain_offset:
            offsets = np.einsum(
                "ij,ij->i",
                self.dst_mesh.points - sample_data.projections,
                sample_data.normals,
            )

            if orient_offset:
                if method in _CURVED_SAMPLE_METHODS:
                    U, V = bezier_vectors(
                        source.points,
                        source_normals,
                        sample_data.geometry,
                        sample_data.uvs,
                        method = method.value,
                    )
                else:
                    U, V = bilinear_vectors(
                        source.points, sample_data.geometry, sample_data.uvs
                    )

                normals           = np.cross(U, V)
                norms             = np.linalg.norm(normals, axis=1, keepdims=True)
                norms[norms == 0] = 1
                normals           = normals / norms
            else:
                normals = sample_data.normals

            resampled_mesh.points += offsets[:, np.newaxis] * normals

        return resampled_mesh

    def resample_morph_target(
        self,
        target_data:   MorphData    | MeshData,
        mode:          ResampleMode            = ResampleMode.SPATIAL,
        method:        SampleMethod | str      = SampleMethod.BILINEAR,
        tolerance:     float        | None     = None,
        use_neighbors: bool                    = True,
        raycast:       bool                    = False,
        forward_only:  bool                    = False,
        twosided:      bool                    = True,
    ) -> MorphData | MeshData:
        """Resamples a morph target data.

        Args:
            target_data: A morph target or mesh data object to resample.
                If mesh data is used, we assume it has the same topology
                as the source mesh, and will also return a mesh data object.
            mode: Data resample mode.
            method: Surface fitting method, in either mode. BILINEAR
                interpolates the offsets across flat patches. BEZIER takes
                the posed source's PN-quad surface minus the rest source's,
                as resample_mesh(method=BEZIER) builds them (GREGORY: the
                same on the Gregory patches), so a destination
                vertex on the rest source's curved surface lands on the posed
                one's. A face next to a moved vertex bends too, as its corner
                normals turn. In SPATIAL mode BEZIER also projects onto the
                curved rest surface.
            tolerance: Tolerance for pruning offsets.
            use_neighbors: If True, use neighboring vertices to prune offsets.
            raycast: SPATIAL only. If True, each destination vertex reads the
                offsets where a ray along its normal hits the source, instead
                of at its closest point; a ray that misses takes the closest
                point. See get_sample_data.
            forward_only: Raycast only. If False, also cast backward and keep
                the closer hit.
            twosided: Raycast only. If False, back-face hits are rejected.

        Returns:
            The resampled data object.

        Raises:
            NotImplementedError: mode is ROBUST_BILINEAR.
            ValueError: raycast in UV mode.
        """
        method = SampleMethod(method)
        if mode == ResampleMode.ROBUST_BILINEAR:
            raise NotImplementedError(
                "Robust resampling for morph targets is not implemented."
            )
        _check_raycast(mode, raycast)

        is_mesh = isinstance(target_data, MeshData)
        if is_mesh:
            target_data = MorphData.from_mesh_data(self.src_mesh, target_data)

        # set morph target data in a zero buffer
        self._buffer[:]                   = 0
        self._buffer[target_data.indices] = target_data.offsets

        # resample the offsets
        out_data = target_data.copy()
        sample_data = self.get_sample_data(
            mode, method, raycast=raycast, forward_only=forward_only, twosided=twosided
        )
        if method in _CURVED_SAMPLE_METHODS:
            out_data.offsets = self._bezier_morph_offsets(sample_data, method)
        else:
            out_data.offsets = sample_data(self._buffer)
        out_data.indices = self._arange

        neighbors = self.dst_mesh.get_edge_vertex_neighbors() if use_neighbors else None
        out_data.prune_offsets(tolerance=tolerance, neighbors=neighbors)

        if is_mesh:
            out_mesh = self.dst_mesh.copy()
            out_mesh.apply_morph_target(out_data)
            return out_mesh
        return out_data

    def resample_skin_weights(
        self,
        skin_data:    SkinData     | CompactSkinData,
        mode:         ResampleMode                   = ResampleMode.SPATIAL,
        method:       SampleMethod | str             = SampleMethod.BILINEAR,
        options:      Any                            = None,
        raycast:      bool                           = False,
        forward_only: bool                           = False,
        twosided:     bool                           = True,
    ) -> SkinData | CompactSkinData:
        """Resamples a skin data.

        Args:
            skin_data: A skin data object to resample.
            mode: Data resample mode.
            method: Surface fitting method -- BILINEAR, BEZIER or GREGORY. The
                two curved ones move the SPATIAL and ROBUST_BILINEAR lookups
                onto the source's curved surface. UV mode takes BILINEAR only.
            options: Transfer options.
            raycast: SPATIAL and ROBUST_BILINEAR only. If True, each
                destination vertex finds its spot where a ray along its normal
                hits the source, instead of at its closest point; a ray that
                misses takes the closest point. See get_sample_data.
            forward_only: Raycast only. If False, also cast backward and keep
                the closer hit.
            twosided: Raycast only. If False, back-face hits are rejected.

        Returns:
            The resampled data object.

        Raises:
            ValueError: method is BEZIER or GREGORY in UV mode. The UV lookup is flat, and
                a curved patch needs normals, which weights do not have: it
                would give the BILINEAR result. Or raycast in UV mode.
        """
        method = SampleMethod(method)
        _check_raycast(mode, raycast)
        _check_flat_method(mode, method)

        is_compact = isinstance(skin_data, CompactSkinData)
        if is_compact:
            skin_data = skin_data.to_skin_data()

        # ensure source skin are normalized
        skin_data.normalize()

        rays     = {"raycast": raycast, "forward_only": forward_only, "twosided": twosided}
        dst_skin = skin_data.copy()
        if mode == ResampleMode.ROBUST_BILINEAR:
            dst_skin.weights = robust_skinweights_transfer_bilinear(
                self._src_mesh,
                skin_data,
                self._dst_mesh,
                options,
                sample_data=self.get_sample_data(ResampleMode.SPATIAL, method, **rays),
            )
        else:
            sample_data      = self.get_sample_data(mode, method, **rays)
            dst_skin.weights = sample_data(skin_data.weights)

        # max infs
        if options:
            dst_skin.set_max_influences(options.max_influences)

        if is_compact:
            return dst_skin.to_compact_skin_data()
        return dst_skin

    def resample_map(
        self,
        map_data:     MapData      | GeomSubsetData,
        method:       SampleMethod | str            = SampleMethod.BILINEAR,
        mode:         ResampleMode                  = ResampleMode.SPATIAL,
        raycast:      bool                          = False,
        forward_only: bool                          = False,
        twosided:     bool                          = True,
        options:      Any                           = None,
    ) -> MapData | GeomSubsetData:
        """Resamples a painted map, or a subset, onto the destination.

        A map's value at a destination point is the blend of the source
        values by the weights of the spot the lookup found for that point; a
        source point the map does not list holds its default_value. Nothing
        normalises or clamps the values: values below 0 or over 1 come through
        as they are. The result keeps the map's name, component_type,
        default_value and categories, and lists the destination points whose
        value differs from default_value.

        A subset goes as GeomSubsetData.to_skin_data and from_skin_data take
        it: its members' points read 1 and the others 0, a destination point
        is a member where that blend is not 0, and a face or an edge is a
        member when any of its points is. The result keeps the subset's name,
        component_type and category.

        Args:
            map_data: A MapData of points (component_type "v"), or a
                GeomSubsetData.
            method: Surface fitting method -- BILINEAR, BEZIER or GREGORY. The
                curved ones move the lookup onto the source's curved surface;
                the blend is still by the weights of the spot found there.
                Refused in UV mode, where the lookup is flat.
            mode: SPATIAL (the closest point, or a ray) or UV.
            raycast: SPATIAL only. If True, each destination point reads the
                source where a ray along its normal hits it, instead of at its
                closest point; a ray that misses takes the closest point. See
                get_sample_data.
            forward_only: Raycast only. If False, also cast backward and keep
                the closer hit.
            twosided: Raycast only. If False, back-face hits are rejected.
            options: Not used: a skin's options cap its influences, and a map
                has none. Anything but None raises ValueError.

        Returns:
            A new MapData or GeomSubsetData of the destination.

        Raises:
            ValueError: raycast, BEZIER or GREGORY in UV mode; options given.
            NotImplementedError: mode is ROBUST_BILINEAR, a transfer made for
                skin weights; or a MapData of faces or edges.
        """
        method = SampleMethod(method)
        _check_raycast(mode, raycast)
        _check_flat_method(mode, method)
        if mode == ResampleMode.ROBUST_BILINEAR:
            raise NotImplementedError(
                "Robust resampling for maps is not implemented: use "
                "ResampleMode.SPATIAL or ResampleMode.UV."
            )
        if options is not None:
            raise ValueError(
                "resample_map takes no options: a skin's options cap its "
                "influences, and a map has none. Leave options at None."
            )
        is_map = isinstance(map_data, MapData)
        if is_map and map_data.component_type != "v":
            raise NotImplementedError(
                f"resample_map reads maps of points (component_type 'v'), not "
                f"'{map_data.component_type}'."
            )

        sample_data = self.get_sample_data(
            mode, method, raycast=raycast, forward_only=forward_only, twosided=twosided
        )
        if not is_map:
            # a member's points read 1, the others 0: from_skin_data keeps
            # each destination point where the blend is not 0
            members         = map_data.to_skin_data(self._src_mesh)
            members.weights = sample_data(members.weights)
            return GeomSubsetData.from_skin_data(
                members,
                mesh_data      = self._dst_mesh,
                name           = map_data.name,
                component_type = map_data.component_type,
                category       = map_data.category,
            )

        # each point's distance from the default is blended, so a point read
        # only off points at the default is exactly at it, and stays unlisted
        default = float(map_data.default_value)
        apart   = map_data.to_dense_array(self._src_mesh.point_count) - default
        values  = default + sample_data(apart[:, np.newaxis])[:, 0]
        listed  = np.flatnonzero(values != default)
        return MapData(
            name           = map_data.name,
            indices        = listed.astype(np.int32),
            values         = values[listed],
            default_value  = map_data.default_value,
            component_type = map_data.component_type,
            categories     = None if map_data.categories is None else list(map_data.categories),
        )

    def resample_uv(
        self,
        uv_data:          UVData       | None = None,
        method:           SampleMethod | str  = SampleMethod.BILINEAR,
        raycast:          bool                = False,
        forward_only:     bool                = False,
        twosided:         bool                = True,
        use_mesh_normals: bool                = True,
        angle_weighted:   bool                = True,
        area_weighted:    bool                = True,
        split_cuts:       bool                = True,
    ) -> UVData:
        """Builds a dst UV set from a src UV set, projected in world space.

        Every destination face takes the source UV shell under its centroid,
        on the flat source faces whatever the method, and all its corners are
        read from that shell. A seam between two source UV shells that runs
        along destination edges therefore splits the result there, instead of
        stretching faces across the atlas. Such a seam cutting through a
        destination face clamps that face's far corners to the shell border.

        A cut inside one shell (an edge whose two faces hold different UVs at
        its ends, in a shell that wraps around to join them elsewhere, as the
        side of a cylinder unwrapped flat) splits the result the same way
        with `split_cuts`, the default: each destination face reads its
        corners only off the source faces it reaches from the face under its
        centroid without crossing a cut, near it, and a corner past a cut is
        read at the nearest point on the face's side of it. Without it, faces
        across such a cut stretch over the atlas.

        Args:
            uv_data: Source UV set, on the source topology. Defaults to src_uv.
            method: Surface fitting method -- BILINEAR, BEZIER or GREGORY.
            raycast: If True, cast a ray from each destination vertex along its
                normal instead of taking the closest point. A ray that misses
                the source takes the closest point.
            forward_only: Raycast only. If False, also cast backward and keep
                the closer hit.
            twosided: Raycast only. If False, back-face hits are rejected.
            use_mesh_normals: Raycast only. If True and dst_mesh stores
                normals, rays follow them, face-varying normals summed per
                vertex; so do the normals derived between its hard_edges
                when it stores none. Otherwise normals
                come from get_vertex_normals().
            angle_weighted: get_vertex_normals() option, for computed normals.
            area_weighted: get_vertex_normals() option, for computed normals.
            split_cuts: True (the default) splits the result at a cut inside a
                shell too; False reads every corner off its face's whole shell,
                as before it, so faces across such a cut stretch.

        Returns:
            A new UV set, named after the source one, with one UV per
            destination vertex and source shell, and with `split_cuts` one
            per side of a cut. Neither mesh is modified.

        Raises:
            RuntimeError: No UV set was given and src_uv is None.
            ValueError: The UV set's faces do not match src_mesh, or it has
                no face with UVs, or, with raycast=True, dst_mesh.normals fits
                neither its vertices nor its face-vertices and has no
                normal_indices (pass use_mesh_normals=False).
            NotImplementedError: A source face with UVs is an n-gon. N-gons
                without UVs are never sampled.
        """
        method = SampleMethod(method)
        src_uv = self.src_uv if uv_data is None else uv_data
        if src_uv is None:
            raise RuntimeError("UV data not supplied.")

        src = self.src_mesh
        dst = self.dst_mesh
        if src_uv.counts.size != src.face_count or np.any(
            (src_uv.counts > 0) & (src_uv.counts != src.counts)
        ):
            raise ValueError("uv_data does not belong to src_mesh: their faces differ.")

        uv_faces = np.flatnonzero(src_uv.counts > 0)
        if uv_faces.size == 0:
            raise ValueError("uv_data has no faces with UVs.")
        _require_no_ngons("resample_uv", src.counts[uv_faces])

        # one UV shell id per source face, -1 on a face without UVs
        shell_of_face = np.full(src.face_count, -1, dtype=np.int64)
        for shell, faces in enumerate(src_uv.shell_faces):
            shell_of_face[faces] = shell
        shell_of_face[src_uv.counts == 0] = -1

        geometry  = dst.geometry
        valid     = geometry >= 0
        corners   = np.where(valid, geometry, 0)
        centroids = (dst.points[corners] * valid[..., None]).sum(axis=1) / dst.counts[:, None]

        vertex_directions = None
        face_directions   = None
        if raycast:
            vertex_directions = self._get_ray_directions(
                use_mesh_normals, angle_weighted, area_weighted
            )
            face_directions       = (vertex_directions[corners] * valid[..., None]).sum(axis=1)
            lengths               = np.linalg.norm(face_directions, axis=1, keepdims=True)
            lengths[lengths == 0] = 1.0
            face_directions /= lengths

        # BEZIER's patches follow the source's vertex normals, folded along
        # its hard edges when it holds them: computed once here, not once per
        # projection below
        surface_normals = None
        curved          = SampleMethod.BEZIER
        if method in _CURVED_SAMPLE_METHODS:
            curved          = method
            surface_normals = src._curve_normals()

        projections, weights, hit_faces = self._project_onto_faces(
            dst.points,
            uv_faces,
            surface_normals,
            directions   = vertex_directions,
            forward_only = forward_only,
            twosided     = twosided,
            method       = curved,
        )
        # a face's shell is read off the flat faces, whatever the method: a
        # face's PN-quad patch can bulge away from its centroid and leave a
        # neighbour's patch, in another shell, closer
        centroid_points, _, centroid_faces = self._project_onto_faces(
            centroids,
            uv_faces,
            None,
            directions   = face_directions,
            forward_only = forward_only,
            twosided     = twosided,
        )

        corner_shell = np.repeat(shell_of_face[centroid_faces], dst.counts)
        corner_faces = hit_faces[dst.indices]
        uvs = compute_samples(
            src_uv.points, weights[dst.indices], src_uv.geometry[corner_faces]
        )
        # where each corner is read, on which source face: split_cuts checks them
        read_points = projections[dst.indices]
        read_faces  = corner_faces.copy()

        # a corner whose vertex landed in another shell sits on or past a
        # seam: read it from its face's shell, at the nearest point there.
        # The stray corners and the source faces are sorted by shell once,
        # so each shell's pass reads only its own runs, and one
        # compute_samples() reads them all: no pass scans the whole mesh
        stray = np.flatnonzero(shell_of_face[corner_faces] != corner_shell)
        if stray.size:
            stray = stray[np.argsort(corner_shell[stray], kind="stable")]
            shells, starts = np.unique(corner_shell[stray], return_index=True)
            ends          = np.append(starts[1:], stray.size)
            face_order    = np.argsort(shell_of_face, kind="stable")
            sorted_shells = shell_of_face[face_order]
            face_starts   = np.searchsorted(sorted_shells, shells, side="left")
            face_ends     = np.searchsorted(sorted_shells, shells, side="right")
            stray_weights = np.empty((stray.size, weights.shape[1]))
            stray_faces   = np.empty(stray.size, dtype=np.int64)
            stray_points  = np.empty((stray.size, read_points.shape[1]))
            for start, end, face_start, face_end in zip(starts, ends, face_starts, face_ends):
                shell_points, shell_weights, shell_faces = self._project_onto_faces(
                    projections[dst.indices[stray[start:end]]],
                    face_order[face_start:face_end],
                    surface_normals,
                    method = curved,
                )
                stray_weights[start:end] = shell_weights
                stray_faces[start:end]   = shell_faces
                stray_points[start:end]  = shell_points
            uvs[stray] = compute_samples(
                src_uv.points, stray_weights, src_uv.geometry[stray_faces]
            )
            read_points[stray] = stray_points
            read_faces[stray]  = stray_faces

        keys = np.stack([dst.indices, corner_shell], axis=1)
        if split_cuts:
            # a corner read past a cut inside its shell is read again on its
            # face's side; then one UV per (vertex, shell) and value
            cut, cut_weights, cut_faces = self._read_beside_cuts(
                src_uv, uv_faces, shell_of_face, centroid_points, centroid_faces, read_points, read_faces, surface_normals, curved
            )
            if cut.size:
                uvs[cut] = compute_samples(src_uv.points, cut_weights, src_uv.geometry[cut_faces])
            uv_indices, uv_points = _weld_uv_values(keys, uvs, src_uv.points)
            return UVData(
                name    = src_uv.name,
                indices = uv_indices,
                counts  = np.array(dst.counts, dtype=np.int32),
                points  = uv_points,
            )

        # weld: one UV vertex per (destination vertex, shell)
        _, first, uv_indices = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )

        return UVData(
            name    = src_uv.name,
            indices = uv_indices.reshape(-1).astype(np.int32),
            counts  = np.array(dst.counts, dtype=np.int32),
            points  = uvs[first],
        )

    def _read_beside_cuts(
        self,
        src_uv:          UVData,
        uv_faces:        np.ndarray,
        shell_of_face:   np.ndarray,
        centroid_points: np.ndarray,
        centroid_faces:  np.ndarray,
        read_points:     np.ndarray,
        read_faces:      np.ndarray,
        surface_normals: np.ndarray | None,
        method:          SampleMethod      = SampleMethod.BEZIER,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """resample_uv's split_cuts: the destination corners read past a cut
        inside their shell, read again on their face's side of it.

        A corner is read where it is (`read_points`, on source face
        `read_faces`) when that face is the one under its destination face's
        centroid (`centroid_faces`, at `centroid_points`) or a neighbour of
        it across an uncut edge. Otherwise the way from the centroid to the
        corner is walked in steps, each step's point taken to the closest
        source face (of `uv_faces`): two faces in a row that share an edge,
        or a vertex, holding different UVs there put a cut on the way, and
        the corner is read again at the nearest point on the faces walked
        before it. Faces in a row that share nothing, or only a vertex of a
        cut with one UV (a cut edge may run between them), are walked again in
        finer steps (4, then 8, 16 and 32 to the way); still apart, the corner is
        read where it is. Only the cuts inside a shell (`shell_of_face`)
        count, the shells' borders are resample_uv's own, and only a way
        that passes near one of them is walked.

        Returns:
            (corners, weights, faces): the corners read again, their (n, 4)
            corner weights and the source faces they are read off.
        """
        src  = self.src_mesh
        dst  = self.dst_mesh
        none = (np.empty(0, dtype=np.int64), np.empty((0, 4)), np.empty(0, dtype=np.int64))

        offsets, neighbours, cuts = _uv_neighbours(src, src_uv)
        cuts = cuts[shell_of_face[cuts[:, 2]] == shell_of_face[cuts[:, 3]]]  # inside a shell
        if not cuts.size:
            return none

        face_count  = src.face_count
        corner_face = np.repeat(np.arange(dst.face_count), dst.counts)
        home        = centroid_faces[corner_face].astype(np.int64)
        faces       = read_faces.astype(np.int64)
        pairs       = np.repeat(np.arange(face_count, dtype=np.int64), np.diff(offsets)) * face_count + neighbours
        near        = (faces == home) | np.isin(home * face_count + faces, pairs)
        pending     = np.flatnonzero(~near)
        if not pending.size:
            return none

        # walk only the ways that pass near a cut: points along the cuts, at
        # most `step` apart, and each way's middle within its half length,
        # half a step and a margin for the surface's bend of the nearest one
        ends    = src.points[cuts[:, :2]]
        lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        step    = max(float(np.median(lengths)) / 2.0, 1e-12)
        pieces  = np.maximum(np.ceil(lengths / step).astype(np.int64), 1)
        of_cut  = np.repeat(np.arange(len(cuts)), pieces + 1)
        at      = (np.arange(of_cut.size) - np.repeat(np.cumsum(pieces + 1) - (pieces + 1), pieces + 1)) / pieces[of_cut]
        marks   = ends[of_cut, 0] + at[:, None] * (ends[of_cut, 1] - ends[of_cut, 0])
        begin   = centroid_points[corner_face[pending]]
        half    = 0.5 * np.linalg.norm(read_points[pending] - begin, axis=1)
        gap, _  = cKDTree(marks).query(0.5 * (begin + read_points[pending]))
        pending = pending[gap <= 1.5 * half + step]
        if not pending.size:
            return none

        on_cuts = np.unique(cuts[:, :2])  # the vertices the cuts run through

        # each face's vertices and the UVs it holds at them, corner for corner
        geometry    = src.geometry
        uv_geometry = np.full(geometry.shape, -1, dtype=np.int64)
        held_uv     = src_uv.geometry
        uv_geometry[:, : held_uv.shape[1]] = held_uv[:, : geometry.shape[1]]

        out_corners, out_weights, out_faces = [], [], []
        for steps in (4, 8, 16, 32):
            # the way's inner points: its ends' faces are known
            begin = centroid_points[corner_face[pending]]
            end   = read_points[pending]
            along = np.linspace(0.0, 1.0, steps + 1)[1:-1]
            walk  = begin[:, None] + along[None, :, None] * (end - begin)[:, None]
            _, _, inner = self._project_onto_faces(walk.reshape(-1, walk.shape[-1]), uv_faces, None)
            under = np.column_stack([home[pending], inner.reshape(len(pending), steps - 1), faces[pending]]).astype(np.int64)

            a, b     = under[:, :-1], under[:, 1:]
            shared   = (geometry[a][..., :, None] == geometry[b][..., None, :]) & (geometry[a][..., :, None] >= 0)
            same_uv  = shared & (uv_geometry[a][..., :, None] == uv_geometry[b][..., None, :])
            n_shared = shared.sum(axis=(-1, -2))
            n_same   = same_uv.sum(axis=(-1, -2))
            cut      = (a != b) & (n_shared > 0) & (n_same < n_shared)
            # faces that touch at one vertex only, on a cut, may hide a cut
            # edge between them: walked again, finer, but at the finest steps
            touch   = np.where(shared.any(axis=-1), geometry[a], -1).max(axis=-1)
            hidden  = (n_shared == 1) & np.isin(touch, on_cuts) & (steps < 32)
            apart   = (a != b) & ((n_shared == 0) | hidden)

            crossed = np.flatnonzero(cut.any(axis=1))
            if crossed.size:
                before = [np.unique(under[row, : int(np.argmax(cut[row])) + 1]) for row in crossed]
                w, f = self._project_onto_each(read_points[pending[crossed]], before, surface_normals, method)
                out_corners.append(pending[crossed])
                out_weights.append(w)
                out_faces.append(f)
            pending = pending[~cut.any(axis=1) & apart.any(axis=1)]  # walk again, finer
            if not pending.size:
                break

        if not out_corners:
            return none
        return np.concatenate(out_corners).astype(np.int64), np.concatenate(out_weights), np.concatenate(out_faces)

    def _project_onto_each(
        self,
        points:          np.ndarray,
        face_sets:       list[np.ndarray],
        surface_normals: np.ndarray | None,
        method:          SampleMethod      = SampleMethod.BEZIER,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Projects each point onto its own set of source faces (closest
        point), in one sample: each set gets its own copy of its faces' points,
        moved apart from the others along x (with its point), so no point
        reaches another's set. Moving both changes no weight.

        Returns:
            ((n, 4) corner weights, source face indices).
        """
        src      = self.src_mesh
        count    = src.point_count
        owner    = np.repeat(np.arange(len(face_sets)), [len(s) for s in face_sets])
        faces    = np.concatenate(face_sets).astype(np.int64)
        geometry = src.geometry[faces][:, :4]
        held     = geometry >= 0

        # each set's own vertices, numbered afresh
        keys = owner[:, None] * count + np.where(held, geometry, 0)
        used, inverse  = np.unique(keys[held], return_inverse=True)
        local       = np.full(geometry.shape, -1, dtype=np.int64)
        local[held] = inverse.reshape(-1)
        vertex, of_set = used % count, used // count

        spacing     = 10.0 * max(float(np.ptp(src.points, axis=0).max()), 1e-9)
        shift       = np.zeros((len(face_sets), src.points.shape[1]))
        shift[:, 0] = np.arange(len(face_sets)) * spacing
        result = sample_patches(
            np.asarray(points, dtype=np.float64) + shift,
            src.points[vertex] + shift[of_set],
            local,
            surface_normals = _normals_of(surface_normals, faces, vertex),
            method          = method.value,
        )
        return result.weights, faces[result.indices]

