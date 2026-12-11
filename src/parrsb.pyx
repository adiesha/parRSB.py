cimport cython
cimport mpi4py.MPI as MPI
cimport mpi4py.libmpi as libmpi

from libc.stddef cimport size_t
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy
from parrsb cimport parrsb_conn_mesh, parrsb_read_mesh

import numpy as np

cdef inline int check_error(bint failed, object exc_type, str message):
    if failed:
        raise exc_type(message)
    return 0

cdef void *parrsb_py_malloc(size_t item_size, size_t count) except *:
    cdef void *ptr
    cdef size_t max_size = <size_t>-1

    if count == 0:
        return NULL

    ptr = malloc(count * item_size)

    if ptr == NULL:
        raise MemoryError(f"Could not allocate memory: count {count}, item_size {item_size}")

    return ptr


cdef class Options:
    cdef parrsb_options_t opts

    def __cinit__(self):
        parrsb_options_get_default(&self.opts)

    def partitioner(self, int partitioner):
        parrsb_options_set_partitioner(self.opts, partitioner)

    def __dealloc__(self):
        parrsb_options_free(&self.opts)


cdef class Mesh:
    cdef unsigned nel, nv, nbcs, ndim
    cdef long long *bcs
    cdef long long *vl
    cdef double *coord
    cdef bint is_connectivity_valid
    cdef public MPI.Comm c

    def __cinit__(self, *args, **kwargs):
        """Initialize safe defaults for either construction path."""
        self.nel = 0
        self.nv = 0
        self.nbcs = 0
        self.ndim = 0

        self.bcs = NULL
        self.vl = NULL
        self.coord = NULL
        self.c = None
        self.is_connectivity_valid = False

    def __init__(self, str name, MPI.Comm comm not None):
        """Collectively load or replace the mesh on the same set of ranks."""
        cdef Mesh replacement
        cdef bytes filename
        cdef int relation

        if self.c is not None:
            relation = self.c.Compare(comm)
            check_error(relation == libmpi.MPI_UNEQUAL, ValueError,
                        "Reload requires the same participating MPI ranks")

        # Agree on local preparation before entering the collective reader.
        ready = False
        try:
            replacement = Mesh.__new__(Mesh)
            filename = name.encode("utf-8") + b"\x00"
            check_error(b"\x00" in filename[:-1], ValueError,
                        "Mesh filename contains a null byte")
            ready = True
        finally:
            ready_count = comm.allreduce(int(ready))
        check_error(ready_count != comm.size, RuntimeError,
                    "Another rank could not prepare the mesh load")

        replacement.c = comm.Dup()
        try:
            ready = False
            try:
                replacement._load_file(filename, name)
                ready = True
            finally:
                ready_count = comm.allreduce(int(ready))
            check_error(ready_count != comm.size, RuntimeError,
                        "Another rank could not load the mesh")
            self._swap_state(replacement)
        finally:
            replacement._release()

    cdef void _load_file(self, bytes filename, str name) except *:
        cdef int err
        err = parrsb_read_mesh(
            &self.nel,
            &self.nv,
            &self.coord,
            &self.nbcs,
            &self.bcs,
            <cython.char *>filename,
            self.c.ob_mpi,
        )
        
        check_error(err != 0, RuntimeError, f"parrsb_read_mesh() failed with error = {err} while trying to read mesh {name}")

        check_error(self.nv != 8, RuntimeError, "Only 3D meshes are supported!")
        
        self.ndim = 3
        self.vl = <long long *>parrsb_py_malloc(
            cython.sizeof(cython.longlong),
            int(self.nel) * int(self.nv),
        )

    cdef void _swap_state(self, Mesh other) noexcept:
        self.coord, other.coord = other.coord, self.coord
        self.bcs, other.bcs = other.bcs, self.bcs
        self.vl, other.vl = other.vl, self.vl
        self.nel, other.nel = other.nel, self.nel
        self.nv, other.nv = other.nv, self.nv
        self.nbcs, other.nbcs = other.nbcs, self.nbcs
        self.ndim, other.ndim = other.ndim, self.ndim
        self.c, other.c = other.c, self.c
        self.is_connectivity_valid, other.is_connectivity_valid = (
            other.is_connectivity_valid, self.is_connectivity_valid
        )

    @staticmethod
    def from_arrays(
        coord,
        MPI.Comm comm not None,
        bcs=None,
    ):
        """Construct a mesh from this rank's local arrays.

        Parameters
        ----------
        coord : array-like, shape (nel, 8, 3)
            Coordinates in native parRSB vertex order.
        comm : mpi4py.MPI.Comm
            Communicator shared by the distributed mesh.
        bcs : integer array-like, shape (nbcs, 4), optional
            Periodic records containing element ID, face ID,
            paired element ID, and paired face ID, using native
            parRSB numbering. None means no periodic records.

        Mesh sizes are inferred from the array shapes. Only 3D
        meshes with eight vertices per element are supported.
        Input arrays are copied into Mesh-owned buffers.
        All ranks in comm must participate in construction.
        """
        cdef Mesh mesh
        cdef const double[:, :, ::1] coord_view
        cdef const long long[:, ::1] bcs_view
        cdef size_t coord_nbytes
        cdef size_t bcs_nbytes

        coord_array = np.ascontiguousarray(
            coord,
            dtype=np.float64,
        )

        check_error(coord_array.ndim != 3, ValueError,"coord must have shape (nel, nv, ndim")

        nel, nv, ndim = coord_array.shape

        check_error(ndim != 3, ValueError, "Only ndim=3 is supported")

        check_error(
            nv != 8,
            ValueError,
            "coord must have eight vertices per element for ndim=3",
        )

        check_error(
            not np.isfinite(coord_array).all(),
            ValueError,
            "coord must contain only finite values",
        )

        bcs_array = (
            np.empty((0, 4), dtype=np.longlong)
            if bcs is None else np.asarray(bcs)
        )

        check_error(
            bcs_array.ndim != 2 or bcs_array.shape[1] != 4,
            ValueError,
            "bcs must have shape (nbcs, 4)",
        )

        nbcs = bcs_array.shape[0]

        if bcs_array.size:
            check_error(
                bcs_array.dtype.kind not in ("i", "u"),
                TypeError,
                "bcs must contain integers",
            )

            limits = np.iinfo(np.longlong)

            check_error(
                int(bcs_array.min()) < limits.min
                or int(bcs_array.max()) > limits.max,
                OverflowError,
                "bcs values must fit in C long long",
            )

        bcs_array = np.ascontiguousarray(
            bcs_array,
            dtype=np.longlong,
        )

        coord_view = coord_array
        bcs_view = bcs_array

        coord_nbytes = coord_array.nbytes
        bcs_nbytes = bcs_array.nbytes

        # Runs __cinit__, but skips the file-loading __init__.
        mesh = Mesh.__new__(Mesh)

        # Cython checks conversion into the unsigned fields.
        mesh.nel = nel
        mesh.nv = nv
        mesh.ndim = ndim
        mesh.nbcs = nbcs

        if coord_nbytes != 0:
            mesh.coord = <double *>malloc(coord_nbytes)
            
            check_error(
                mesh.coord == NULL,
                MemoryError,
                "Could not allocate mesh coordinates",
            )

            memcpy(
                mesh.coord,
                &coord_view[0, 0, 0],
                coord_nbytes,
            )

        if bcs_nbytes != 0:
            mesh.bcs = <long long *>malloc(bcs_nbytes)

            check_error(
                mesh.bcs == NULL,
                MemoryError,
                "Could not allocate periodic faces",
            )

            memcpy(
                mesh.bcs,
                &bcs_view[0, 0],
                bcs_nbytes,
            )

        mesh.vl = <long long *>parrsb_py_malloc(
            cython.sizeof(cython.longlong),
            int(mesh.nel) * int(mesh.nv),
        )
        mesh.c = comm.Dup()

        return mesh

    cdef _parrsb_conn_mesh(self, double tol=0.2):
        cdef int err

        self.is_connectivity_valid = False
        err = parrsb_conn_mesh(
            self.vl,
            self.coord,
            self.nel,
            self.ndim,
            self.bcs,
            self.nbcs,
            tol,
            self.c.ob_mpi,
        )
        self.is_connectivity_valid = err == 0
        return err

    def partition(self, Options opts=None):
        """Partition collectively, reusing previously computed connectivity.

        All ranks must call connectivity and partition in the same order.
        """
        cdef int err

        if not self.is_connectivity_valid:
            err = self._parrsb_conn_mesh()

            check_error(
                err != 0,
                RuntimeError,
                f"parrsb_conn_mesh() failed with error = {err}",
            )

        opts_ = Options() if opts is None else opts

        cdef size_t part_nbytes = (
            int(self.nel) * cython.sizeof(cython.int)
        )
        cdef int *part = NULL

        if part_nbytes != 0:
            part = <int *>malloc(part_nbytes)

            check_error(
                part == NULL,
                MemoryError,
                "Could not allocate partition output",
            )

        try:
            err = parrsb_part_mesh(
                part,
                self.vl,
                self.coord,
                self.nel,
                self.nv,
                opts_.opts,
                self.c.ob_mpi,
            )

            check_error(
                err != 0,
                RuntimeError,
                f"parrsb_part_mesh() failed with error = {err}",
            )

            arr = np.zeros(self.nel, dtype=np.int32)

            for e in range(self.nel):
                arr[e] = part[e]

            return arr
        finally:
            free(part)

    def connectivity(self, double tol):
        """Compute and store connectivity collectively using the given tolerance."""
        cdef int err = self._parrsb_conn_mesh(tol)

        check_error(
            err != 0,
            RuntimeError,
            f"parrsb_conn_mesh() failed with error = {err}",
        )

    @property
    def vertices(self):
        """Return a copy of stored vertex IDs; connectivity must be computed first."""
        check_error(
            not self.is_connectivity_valid,
            RuntimeError,
            "Connectivity has not been computed successfully",
        )

        arr = np.zeros(
            (self.nel, self.nv),
            dtype=np.int64,
        )

        for e in range(self.nel):
            for v in range(self.nv):
                arr[e, v] = self.vl[e * self.nv + v]

        return arr

    @property
    def coordinates(self):
        """Return a copy of coordinates with shape (nel, nv, ndim)."""
        cdef double[:, :, ::1] view
        cdef size_t nbytes

        arr = np.empty(
            (self.nel, self.nv, self.ndim),
            dtype=np.float64,
        )

        view = arr
        nbytes = arr.nbytes

        if nbytes != 0:
            memcpy(
                &view[0, 0, 0],
                self.coord,
                nbytes,
            )

        return arr

    @property
    def periodic_faces(self):
        """Return a copy of periodic records with shape (nbcs, 4)."""
        cdef long long[:, ::1] view
        cdef size_t nbytes

        arr = np.empty(
            (self.nbcs, 4),
            dtype=np.longlong,
        )

        view = arr
        nbytes = arr.nbytes

        if nbytes != 0:
            memcpy(
                &view[0, 0],
                self.bcs,
                nbytes,
            )

        return arr

    @property
    def num_vertices(self):
        return self.nv

    @property
    def num_elements(self):
        return self.nel

    @property
    def num_dimensions(self):
        return self.ndim

    @property
    def num_periodic_faces(self):
        return self.nbcs

    cdef void _release(self) except *:
        cdef int finalized
        free(self.bcs)
        free(self.coord)
        free(self.vl)
        self.bcs = NULL
        self.coord = NULL
        self.vl = NULL
        if self.c is not None and self.c.ob_mpi != libmpi.MPI_COMM_NULL:
            if libmpi.MPI_Finalized(&finalized) == libmpi.MPI_SUCCESS and not finalized:
                self.c.Free()
        self.c = None

    def __dealloc__(self):
        self._release()
