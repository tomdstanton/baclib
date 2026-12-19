<div align="center">
  <h1>baclib</h1>
  <p><b>High-performance Python library for bacterial genomics</b></p>
  <p>
    <a href="https://github.com/tomdstanton/baclib/actions/workflows/ci.yml"><img
    src="https://github.com/tomdstanton/baclib/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="https://pypi.org/project/baclib/"><img src="https://img.shields.io/pypi/v/baclib" alt="PyPI"></a>
    <a href="https://pypi.org/project/baclib/"><img src="https://img.shields.io/pypi/pyversions/baclib" alt="Python
    3.14+"></a>
    <a href="https://tomdstanton.github.io/baclib/"><img src="https://img.shields.io/badge/docs-online-blue"
    alt="Docs"></a>
    <a href="https://github.com/tomdstanton/baclib/blob/main/LICENSE"><img
    src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License: GPL-3.0"></a>
  </p>
</div>

---

> [!CAUTION]
> `baclib` is currently under alpha-phase construction - whilst everything is tested before commit,
> the API may experience frequent breaking changes.


## Quickstart

Install `baclib` from PyPI
```shell
uv add baclib
# OR
uv pip install baclib
# OR 
pip install baclib
```

Now you're ready to analyse some genomes:
```python

```

## Features

### Array-first, columnar computing

<img align="right" src="https://i.imgflip.com/b8ax0h.jpg" alt="arrays everywhere" width="400">

`baclib` is designed around a batched, structure-of-arrays infrastructure. Think of every entity as an immutable container of columns, which are implemented as `numpy` arrays.

This allows us to perform the same operation, on multiple entries at once! This is called **vectorisation**, and is
perfect for microbial genomics when almost all operations consist of multiple entries.

### A new file format, tailored for microbial genomics

[`.bacz`](https://tomdstanton.github.io/baclib/reference/baclib/io/bacz/) is `baclib`'s single-file save format. 

It saves `Struct`s and large biological datasets in their exact ready-to-use array layout, compressed in independent chunks with a table of contents at the end so you can jump straight to any record without unpacking the whole file.

Standard compressed files (like .fasta.gz or .csv.gz) are like a rolled-up scroll: to reach record #5,000,000, your computer has to unroll and read records 1 through 4,999,999 from the start, converting text back into numbers every time.

A `.bacz` file is like a book with an index in the back:
 - Data is stored in ready-made array columns split into bite-sized chapters (chunks), and each chapter is compressed
   independently. 
 - The last few bytes of the file hold a table of contents listing exactly where every column and chunk starts. 
 - When you open a 50 GB .bacz file on a normal laptop, baclib reads just that back index in milliseconds and jumps 
   directly to the exact page you asked for.

**Works on datasets bigger than your RAM**:
With BatchStore.open("genomes.bacz", Seqs), you can grab a single item (`store[42_000]`) or loop through manageable 
batches (`store.iter_batches()`) without ever loading the whole file into memory.

**No slow text re-parsing**:
Unlike FASTA, GFF, or CSV — where loading means splitting lines and converting text characters
back into numbers, `.bacz` stores the exact binary arrays Struct and Rust already use (and if saved uncompressed, the
operating system can open it almost instantly in place without copying it into RAM).

**Safe to share (no pickle)**:
Python's built-in .pkl files can execute hidden malicious code when loaded and often break
when code changes; .bacz stores only raw array data and a simple field list, so opening an untrusted file can never run
code.

**Small files using standard Zstandard**:
Compressed .bacz files use standard Zstandard (zstd) compression under the hood, giving you .gz-style space savings 
(actually smaller and much faster) without losing the ability to jump around randomly.


