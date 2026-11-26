#!/bin/sh
# edgezip 0.14 (LTCB enwik9 entry): build the coder and the word transform. Integer-only C11, no dependencies.
set -e
F="-DHIST=1 -DMIX3=1 -DAPM3=1 -DCHK=1 -DMIXF=1 -DXCTX=1 -DNEWCTX=1 -DAPMR=6 -DESH=13 -DLIMHI=15 -DMIXLR=1 -DAPM5=1 -DMM2=1 -DMINLEN2=12 -DBUFBITS=24 -DWRTA=1"
gcc -O2 -std=c11 $F -o ez edgezip.c -lm
gcc -O2 -std=c11 -o wrt wrt.c
# compress:   WRT_ORDER=2 ./wrt e enwik9 enwik9.w 16000 && ./ez c enwik9.w enwik9.ez 4294967295 27
# decompress: ./ez d enwik9.ez enwik9.w && ./wrt d enwik9.w enwik9
