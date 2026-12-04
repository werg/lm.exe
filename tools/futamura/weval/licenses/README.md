# Toolchain and linked runtime notices

The WASM artifacts were built with WASI SDK 28.0 at commit `0599c9f3fb9e502456149f291c944eb990280649`. Its source tree pins wasi-libc at `d181bdd429f0067c92d817909b01e4970ad7d70a` and LLVM at `222fc11f2b8f25f6a0f4976272ef1bb7bf49521d`. These notices accompany the linked runtime code in the archive. [SDK source and submodule pins](https://github.com/WebAssembly/wasi-sdk/tree/0599c9f3fb9e502456149f291c944eb990280649/src) · [SDK license](wasi-sdk.txt) · [LLVM compiler-rt license](compiler-rt.txt) · [wasi-libc license summary](wasi-libc.txt)

The wasi-libc summary identifies its [Apache 2 with LLVM exceptions](wasi-libc-LICENSE-APACHE-LLVM.txt), [Apache 2](wasi-libc-LICENSE-APACHE.txt), and [MIT](wasi-libc-LICENSE-MIT.txt) terms. The upstream tree includes notices for [cloudlibc](cloudlibc.txt), [musl](musl.txt), [musl-fts](musl-fts.txt), [dlmalloc](dlmalloc.txt) and [emmalloc](emmalloc.txt).
