# sites/_common.sh — site-neutral environment preparation
#
# Sourced by run_study.sh and setup_site.sh after the site profile. The
# leading underscore keeps it out of the --site listing: it is shared
# code, not a cluster.
#
# shellcheck shell=bash
# shellcheck disable=SC2034

#: Shared objects that commonly go missing, and the wheel that carries
#: each one. Used to turn an opaque ImportError into an instruction.
MEDVISION_LIB_PACKAGES="
libnvshmem_host nvidia-nvshmem-cu12
libcudnn nvidia-cudnn-cu12
libcublas nvidia-cublas-cu12
libcublasLt nvidia-cublas-cu12
libnccl nvidia-nccl-cu12
libcufft nvidia-cufft-cu12
libcusparse nvidia-cusparse-cu12
libcusolver nvidia-cusolver-cu12
libcurand nvidia-curand-cu12
libnvjitlink nvidia-nvjitlink-cu12
libcupti nvidia-cuda-cupti-cu12
"

# ════════════════════════════════════════════════════════════════════
#  PyTorch's bundled CUDA libraries
# ════════════════════════════════════════════════════════════════════
#
# A pip-installed PyTorch keeps its CUDA runtime in two places inside
# site-packages: `torch/lib/` and `nvidia/<component>/lib/`. The wheels
# normally rpath their way to each other, but that breaks when a conda
# environment is assembled from mixed sources, and the symptom is an
# ImportError naming one shared object:
#
#     ImportError: libnvshmem_host.so.3: cannot open shared object file
#
# Putting those directories on LD_LIBRARY_PATH fixes it.
#
# The directories are found WITHOUT importing torch — `importlib.
# find_spec` locates the package without executing it. That matters:
# importing torch is the thing that fails, so a discovery step that
# imports it finds nothing and silently leaves the path unset.

medvision_prepare_libraries() {
    local py="${PYTHON:-python3}"
    local dirs

    dirs="$("$py" -c '
import importlib.util, os
out = []
spec = importlib.util.find_spec("torch")
if spec and spec.origin:
    pkg = os.path.dirname(spec.origin)
    lib = os.path.join(pkg, "lib")
    if os.path.isdir(lib):
        out.append(lib)
    # site-packages/nvidia/<component>/lib
    site = os.path.dirname(pkg)
    nvidia = os.path.join(site, "nvidia")
    if os.path.isdir(nvidia):
        for name in sorted(os.listdir(nvidia)):
            d = os.path.join(nvidia, name, "lib")
            if os.path.isdir(d):
                out.append(d)
print(os.pathsep.join(out))
' 2>/dev/null)"

    # A conda environment keeps shared objects in its own lib/ as well,
    # and a conda-installed CUDA component lands there rather than in
    # site-packages.
    if [[ -n "${CONDA_PREFIX:-}" && -d "$CONDA_PREFIX/lib" ]]; then
        dirs="${dirs:+$dirs:}$CONDA_PREFIX/lib"
    fi
    if [[ -n "${VIRTUAL_ENV:-}" && -d "$VIRTUAL_ENV/lib" ]]; then
        dirs="${dirs:+$dirs:}$VIRTUAL_ENV/lib"
    fi

    if [[ -n "$dirs" ]]; then
        export LD_LIBRARY_PATH="${dirs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        local count
        count=$(awk -F: '{print NF}' <<< "$dirs")
        if [[ "$count" -eq 1 ]]; then
            echo "CUDA libraries: 1 directory added to LD_LIBRARY_PATH"
        else
            echo "CUDA libraries: $count directories added to LD_LIBRARY_PATH"
        fi
    else
        echo "WARNING: could not locate torch's library directories." >&2
    fi
}

# ════════════════════════════════════════════════════════════════════
#  Does torch actually import?
# ════════════════════════════════════════════════════════════════════
#
# Checked before any model is loaded, because the alternative is finding
# out inside each of eight configurations in turn — which is how one
# missing shared object produced two identical tracebacks and an
# eight-second job.

medvision_check_torch() {
    local py="${PYTHON:-python3}"
    local output rc

    output="$("$py" -c 'import torch; print(torch.__version__)' 2>&1)"
    rc=$?
    if [[ $rc -eq 0 ]]; then
        echo "torch $output imports"
        return 0
    fi

    echo "ERROR: torch does not import in this environment." >&2
    echo "  $output" | tail -3 >&2

    # Name the wheel for the missing object, if it is one we know.
    local missing package
    missing="$(grep -oE 'lib[A-Za-z0-9_]+\.so[0-9.]*' <<< "$output" \
               | head -1)"
    if [[ -n "$missing" ]]; then
        local stem="${missing%%.so*}"
        package="$(awk -v s="$stem" '$1 == s {print $2; exit}' \
                   <<< "$MEDVISION_LIB_PACKAGES")"
        echo >&2
        echo "  Missing shared object: $missing" >&2
        if [[ -n "$package" ]]; then
            echo "  It ships in the '$package' wheel. Install it into" >&2
            echo "  this environment, on a login node:" >&2
            echo >&2
            echo "      conda activate ${CONDA_DEFAULT_ENV:-<env>}" >&2
            echo "      pip install $package" >&2
        else
            echo "  Find it with:  find \$CONDA_PREFIX -name '$missing*'" >&2
            echo "  and add its directory to LD_LIBRARY_PATH." >&2
        fi
        echo >&2
        echo "  If it is installed somewhere else, find it with:" >&2
        echo "      find \${CONDA_PREFIX:-\$VIRTUAL_ENV} -name '$missing*'" >&2
        echo "  and put that directory on LD_LIBRARY_PATH, which is now:" >&2
        local shown="${LD_LIBRARY_PATH:-<empty>}"
        tr ':' '\n' <<< "$shown" | sed 's/^/      /' >&2
    fi
    return 1
}
