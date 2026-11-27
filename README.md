# edgezip

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24577795.svg)](https://doi.org/10.5281/zenodo.24577795)

A portable, integer-only context-mixing compressor in C11. Every number in the model and the coder is an integer, so
an archive decodes to the same bytes on any CPU, compiler and in WebAssembly (earlier versions were checked
byte-identical between arm64, x86-64 and wasm32).

Design family: PAQ / lpaq context mixing (Matt Mahoney); the code is written from scratch. Hashed context models of
orders 0-6 and words with indirect bit-history states, two match models, an online mixer with integer weights and a
chain of APM stages, plus a reversible word transform (`wrt.c`) whose dictionary is built from the input and stored
in the archive. Several model changes were found by an LLM-driven evolutionary search over this source and kept only
when they reduced the size on a held-out slice and decoded exactly.

## Large Text Compression Benchmark (enwik9), version 0.14

| | |
|---|---|
| enwik9 compressed | 143,687,928 bytes |
| decompressor (zip of `edgezip.c`, `wrt.c`, `build.sh`) | 15,945 bytes |
| total | 143,703,873 bytes |
| compress / decompress | 15,193 s / 15,404 s, one thread |
| peak memory | 21,177 MB |
| decode | identical to enwik9 (sha256 159b8535...3744bc) |

Machine: Kaggle CPU notebook (Google Cloud x86-64, 4 vCPUs, ~30 GB RAM, Ubuntu, gcc -O2).

## Build and run

```sh
sh build.sh
# compress
WRT_ORDER=2 ./wrt e enwik9 enwik9.w 16000 && ./ez c enwik9.w enwik9.ez 4294967295 27
# decompress
./ez d enwik9.ez enwik9.w && ./wrt d enwik9.w enwik9
```

The last argument of `ez c` is log2 of the slots per context table (27 needs about 21 GB; smaller values use much less memory and give
a larger archive). It is stored in the archive header, so decompression needs no options.

## License

MIT

## Citation

Razikov, S. (2026). edgezip: a portable integer-only context-mixing compressor. Zenodo. https://doi.org/10.5281/zenodo.24577795
