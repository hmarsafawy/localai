# The app's database

The app's own records go in one SQLite file: `localai.db` in the data folder
(`LOCALAI_DATA_DIR`, the app's own folder by default). Chat history comes first
([conversations.md](conversations.md)), then accounts, records of attachments,
and documents for retrieval.
`services/database.py` opens the file, and `services/migrations.py` holds its
schema.

What stays out of it:
- **Model and runtime records.** These stay as JSON files next to the files they describe, so they move or vanish together with them.
- **Large files: pictures made in conversations now, and attachments later.** These belong on disk, with only a record of them in the database. A picture is `images/<id>.png` in the data folder, and a 1024×1024 one is about 2 MB. Its file is written before its record, and deleted after it, so a record always had its file. If the app is killed in between, a file can be left that nothing refers to. SQLite's own guidance is that data larger than about 100 KB is faster read from a file of its own. Large files would also bloat the database and every backup of it.

## Why SQLite

- **It runs inside the app, as part of Python.** Nothing has to be installed or kept running beside the app, on Windows or Linux, and CI needs no database service.
- **The app is one process.** Jobs and running models live in its memory, so it can't run as several copies anyway. SQLite's main limit, one write at a time, never has another process to contend with.
- **The load is small.**
  - The GPU, not the database, sets the pace.
  - A reply takes seconds to generate, while saving it takes a fraction of a millisecond (measured below).
  - A faster database wouldn't make anything feel faster.
- **Backing up is copying the folder,** pictures included. That's true once the app has stopped; while it runs, use SQLite's online backup.

Postgres becomes the better choice when one of these holds:
- several copies of the app, on different machines, share one set of accounts and history;
- vector search has to cover millions of chunks at once (pgvector has an index, and sqlite-vec doesn't);
- or the data has to live on a managed database server.

Moving would mean swapping `services/database.py` and the queries that use it. Everything else in the app reaches the data through those.

## The settings

Each is set when the database is opened, in `Database._configure`:

| Setting | What it does | Why |
|---|---|---|
| `auto_vacuum = INCREMENTAL` | Lets deleted pages be given back to the disk, with `Database.reclaim_space()` | Without it the file never shrinks. It can only be turned on before the first table exists, which is why it's the first thing set. |
| `journal_mode = WAL` | Writes go to a separate log, which is merged into the file later | A reader sees the last commit instead of waiting for a write to finish. It's stored in the file, so it stays on. |
| `synchronous = NORMAL` | Flushes to disk when the log is merged, not at every commit | 0.03 ms per commit instead of 0.29 ms. A crash of the app loses nothing; a power cut can lose the last commits made before it. |
| `foreign_keys = ON` | Enforces references between tables | SQLite has them off by default. On, deleting a conversation deletes its messages, and nothing can refer to a row that isn't there. |
| Busy timeout, 5 s | How long to wait when another program has the file locked | A backup tool reading the file makes the app wait instead of failing at once. |

There's one connection. `Database.transaction()` takes a lock for the whole
transaction, so threads take turns, and begins with `BEGIN IMMEDIATE`. That
takes SQLite's write lock up front, so a transaction that reads and then writes
can't fail halfway because another wrote first.

## Migrations

- **What a migration is:** each entry in `MIGRATIONS` is a SQL script. A database records how many it has run in `PRAGMA user_version`. When the app opens it, it runs the ones the database hasn't had, in order.
- **One transaction per migration:** each runs together with the change to `user_version`, so a migration that fails leaves the database at the version before it.
- **A database newer than the app is refused**, with a message that says so. Downgrading the app would otherwise run old code against a schema it doesn't know.
- **A migration that has shipped is never edited or moved.** Databases that ran it wouldn't run it again. A change is always a new migration.

## Limits

The measurements are from a Windows 10 machine with an NVMe SSD, on 2026-12-03, with Python 3.12.10 and SQLite 3.49.1. Ubuntu 24.04's Python has SQLite 3.45.1, which has the same features (FTS5, JSON, loadable extensions).

### Writing

The test inserted messages of about 1 KB, one transaction each, in WAL mode:

| | `synchronous = FULL` | `synchronous = NORMAL` (used) |
|---|---|---|
| One thread | 0.29 ms per message (3,400/s) | 0.03 ms (36,800/s) |
| 8 threads at once | 2,300/s | 13,800/s |

- **What it means:** one chat turn is one transaction. Even with every slot of a busy llama-server answering at once, replies finish at a few per second, thousands of times below this.
- **When it would be a problem:** a single long write transaction holds the write lock for as long as it runs. An example would be adding a 500-page document's chunks in one go. Such writes must go in batches, so a chat message never waits behind them.

### Size

The test database held 10,000 conversations of 50 messages each, so 500,000 messages. Each message was 100–400 words drawn from a 30,000-word vocabulary with a Zipf distribution, so the words repeat the way they do in real text. That came to 757 MiB of text.

| What | Result |
|---|---|
| File size | 1,015 MiB, so 1.34× the text: the extra is the index, each row's header, and pages that aren't completely filled. |
| With a full-text index (FTS5) | 1,275 MiB, so 1.68× the text. Building the index took 15 s. |
| Opening one conversation (50 messages) | 0.03 ms |
| Listing a user's 20 latest conversations | 0.01 ms |
| Searching for a rare word, best 20 matches | 0.10 ms |
| Searching for a word that's in most messages, best 20 matches | 106 ms |
| One 10 MiB message, saved / read back | 198 ms / 8 ms |
| One 100 MiB message, saved / read back | 1.2 s / 81 ms |

The read times are with the file in the operating system's cache. The first read after a restart comes from the disk and takes longer; that wasn't measured.

- **Opening a conversation doesn't get slower as the database grows.** It goes through an index on `(conversation_id, id)`.
- **The slow search** is a word that appears in most messages. Ranking has to score every match, so the time grows with the number of matches: about 1 s at 5 million messages, 10× the test. Searching newest-first, or only one user's messages, avoids it.
- **The hard limits are far away:**
  - one value can be at most 1,000,000,000 bytes (`SQLITE_LIMIT_LENGTH`, read from this build);
  - a database can be at most 4,294,967,294 pages × 4 KiB = 16 TiB.
- **For comparison:** a model with a 128K-token context reads about 0.5 MB of text (4 bytes per token or so), and the app's target context is 16K tokens, about 12,000 English words.
- **How fast it grows, worked out:**
  - say 100 people send 50 messages a day each, of 1.6 KB (the test's average);
  - that's 5,000 × 1.6 KB = 8 MB of text a day;
  - × 1.68 with a search index ≈ 13 MB on disk a day, about 5 GB a year.

  The disk fills long before SQLite's limits matter.
- **Keep large columns last in a table, and leave them out of queries that don't need them.** SQLite reads a large value only when a query asks for that column. That's what keeps listing conversations from touching message text.

### Vector search

Vectors for retrieval would use sqlite-vec, a SQLite extension installed with
pip. It compares the query with every stored vector; there's no index. The test
used sqlite-vec 0.1.9, 768-dimension float32 vectors, and the 10 nearest matches:

| Chunks | Search all of them | Search one user's (1 of 20, as a partition key) | File size |
|---|---|---|---|
| 10,000 | 30 ms | 1.8 ms | 60 MiB |
| 100,000 | 159 ms | 8 ms | 303 MiB |

- **What one chunk costs:** each vector is 768 × 4 bytes ≈ 3 KB, so 100,000 chunks take about 300 MiB.
- **Search time grows with the number of chunks searched:** about 1.6 s at a million, extrapolated from the 100,000 run.
- **Searches are within one user's chunks, as a partition.** What matters then is the size of the largest user's documents, not everyone's.
- **When it would be a problem:** past about 300,000 chunks in one search. Then the vectors alone would move to a store with an index, such as LanceDB (which also runs inside the app) or pgvector.

### Things SQLite can't do here

- **Network drives.** The app won't open its database on one. See [Network drives](#network-drives) below.
- **Several app processes on different machines.** See "Why SQLite" above.

## Network drives

The app won't start with its database on a network drive. It stops with a
message saying to set `LOCALAI_DATA_DIR` to a folder on a local disk, and that
the models can stay on the share through `LOCALAI_MODELS_DIR`. The check is in
`services/network_drives.py`, and `Database.open()` makes it before it creates
anything.

### Why

SQLite keeps two writers apart with a lock on the file. In WAL mode, it also
keeps an index of the log in memory that every process using the file shares.
[SQLite's documentation](https://www.sqlite.org/wal.html) says every process
using a WAL database must be on the same computer, and that WAL doesn't work
over a network filesystem.

Measured on 2026-12-04, on Windows 10 (Python 3.12.10, SQLite 3.49.1) and its
WSL 2 Ubuntu 24.04 (Python 3.12.3, SQLite 3.45.1), with the app's settings:
1. One process held the write lock: `BEGIN IMMEDIATE` and an insert, held for 6 s.
2. A second process tried to write, with a 0.5 s busy timeout.

| The file is on | The two processes | The second writer |
|---|---|---|
| A local disk (NTFS, or ext4 in WSL) | Both on the same system | Refused after 0.5 s: `database is locked` |
| An SMB share (`\localhost\C$`) | Both on Windows | Refused after 0.6 s: `database is locked` |
| `/mnt/c` in WSL, which is 9p | Both in WSL | Refused after 0.5 s: `database is locked` |
| `C:`, also seen as `/mnt/c` | WSL holds the lock, and Windows writes | **Got in at once, and its commit succeeded. Afterwards its row wasn't in the file**, and `PRAGMA integrity_check` still said `ok`. This happened in 3 runs out of 3. |
| `C:`, also seen as `/mnt/c` | Windows holds the lock, and WSL opens the file | `disk I/O error` |

- **On one computer, a share's lock holds.**
- **Across the boundary, it doesn't.** Windows and WSL are two kernels, the way two computers on a share are. Each side's lock and log index are its own, so one side's write was lost without an error.
- **SMB between two real computers** couldn't be tried here. It's the case SQLite's documentation warns about.

Why refuse instead of warning:
- **The loss is silent.** Nothing reports it, not even the integrity check, so a warning in a log would be the only sign.
- **Two users of the file are easy to end up with:**
  - a second copy of the app;
  - or the app started from both Windows and WSL. The data folder defaults to the app's own folder, so both copies would use the same `localai.db`.

### How a network drive is recognised

Links are followed first, so a folder that leads to a share counts as the share.

**Windows:** the type `GetDriveTypeW` gives the root of the file's drive. Remote (4) is refused. Measured on this machine:

| Path | Drive type |
|---|---|
| `C:\Users` | Fixed (3) |
| `\localhost\C$\Users`, an SMB share | Remote (4) |
| `Q:\Users`, with `Q:` mapped to `\localhost\C$` | Remote (4). Following links turns it into `\localhost\C$\Users` first. |
| `\wsl$\Ubuntu\tmp` and `\wsl.localhost\Ubuntu\home`, WSL's files | Remote (4) |
| `\nosuchhost\share\x` | No root directory (1). It isn't refused, but creating the folder fails anyway. |

**Linux:** the filesystem type of the mount that holds the file, from `/proc/self/mounts`. When mounts are nested, the deepest mount point that contains the path counts. These types are refused:

| Type | What it is |
|---|---|
| `nfs`, `nfs4` | NFS shares |
| `cifs`, `smb3` | Windows (SMB) shares. The kernel's SMB client registers both names. |
| `9p` | How WSL 2 shows the Windows drives (`/mnt/c`, measured above). Virtual machines share their host's folders this way too. |

- **In WSL, a local disk means Linux's own files,** such as a folder under your home folder.
- **If the mounts can't be read, the path counts as local.**
- **macOS isn't checked.**
