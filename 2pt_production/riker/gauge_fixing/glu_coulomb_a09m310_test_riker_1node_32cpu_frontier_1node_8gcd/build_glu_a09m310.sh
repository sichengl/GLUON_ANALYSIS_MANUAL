#!/bin/bash
# Invoke inside an allocated Riker CPU job. Build in a new directory, offline.
set -euo pipefail
if [[ $# != 2 || $1 != /* || $2 != /* ]]; then
    echo "usage: bash build_glu_a09m310.sh ABSOLUTE_VENDOR_DIR ABSOLUTE_RUN_DIR" >&2
    exit 2
fi
vendor=$1
run=$2
build=$run/build
mkdir "$build"
cd "$build"
export CC=gcc
gcc --version
make --version
jobs=12
if (( SLURM_CPUS_PER_TASK < jobs )); then jobs=$SLURM_CPUS_PER_TASK; fi
unset CFLAGS CPPFLAGS LDFLAGS LIBS
fftw=$build/fftw
echo "56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467  $vendor/fftw-3.3.10.tar.gz" | sha256sum -c -
tar -xzf "$vendor/fftw-3.3.10.tar.gz"
(
    cd fftw-3.3.10
    # GLU distributes independent 3D transforms across OpenMP threads itself.
    CFLAGS="-O3 -march=native" bash ./configure --prefix="$fftw" --libdir="$fftw/lib" \
        --enable-static --disable-shared --disable-fortran --enable-sse2 --enable-avx --enable-avx2
    make -j"$jobs"
    make install
)
test -s "$fftw/lib/libfftw3.a"
cp -R "$vendor/GLU" source
cd source
# scp may reset source timestamps. Keep the generated configure and Makefiles
# from upstream instead of requiring the same autoconf/automake versions.
touch aclocal.m4
touch configure config.h.in Makefile.in src/Makefile.in tests/Makefile.in
CFLAGS="-O3 -march=native -std=gnu11 -D_GNU_SOURCE -fopenmp -fno-strict-aliasing" \
    bash ./configure --prefix="$build/glu" --with-fftw="$fftw/"
grep '^#define HAVE_FFTW3_H' config.h
grep '^#define HAVE_OMP_H' config.h
grep -F "$fftw/lib/libfftw3.a" src/Makefile
if grep -E '^#define (SINGLE_PREC|GLU_GFIX_SD|OVERRELAXED_GF|OUT_SINGLE)\b' config.h; then
    echo "Unexpected GLU settings, need double precision FACG" >&2
    exit 1
fi
make -j"$jobs" -C src GLU
cp src/GLU "$run/GLU"
cp config.h "$run/glu_config.h"
"$run/GLU" --autoin=COULOMB | grep -F 'GFTYPE = COULOMB'
sha256sum "$run/GLU"
