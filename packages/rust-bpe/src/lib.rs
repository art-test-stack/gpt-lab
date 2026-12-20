//! Incremental weighted byte BPE. A single scratch database shares its page
//! cache across all word shards, postings and the global frequency ranking.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use redb::{Database, ReadableTable, Table, TableDefinition, WriteTransaction};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

type Pair = (u32, u32);
type WordId = (u64, u32); // shard, local row
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const WORDS: TableDefinition<WordId, (u64, &[u8])> = TableDefinition::new("words");
const POSTINGS: TableDefinition<(Pair, WordId), ()> = TableDefinition::new("postings");
const COUNTS: TableDefinition<Pair, u64> = TableDefinition::new("counts");
// Ascending (!frequency, left, right) gives the Python reference tie break.
const RANKING: TableDefinition<(u64, Pair), ()> = TableDefinition::new("ranking");

struct Index<'a> {
    words: Table<'a, WordId, (u64, &'static [u8])>,
    postings: Table<'a, (Pair, WordId), ()>,
    counts: Table<'a, Pair, u64>,
    ranking: Table<'a, (u64, Pair), ()>,
}

impl<'a> Index<'a> {
    fn open(tx: &'a WriteTransaction) -> Result<Self> {
        Ok(Self {
            words: tx.open_table(WORDS)?,
            postings: tx.open_table(POSTINGS)?,
            counts: tx.open_table(COUNTS)?,
            ranking: tx.open_table(RANKING)?,
        })
    }

    fn apply(&mut self, changes: BTreeMap<Pair, i128>) -> Result<()> {
        for (pair, delta) in changes {
            if delta == 0 {
                continue;
            }
            let old = self.counts.get(pair)?.map_or(0, |v| v.value());
            let new = u64::try_from(i128::from(old) + delta)?;
            if old != 0 {
                self.ranking.remove((!old, pair))?;
            }
            if new == 0 {
                self.counts.remove(pair)?;
            } else {
                self.counts.insert(pair, new)?;
                self.ranking.insert((!new, pair), ())?;
            }
        }
        Ok(())
    }

    fn store(&mut self, id: WordId, weight: u64, ids: &[u32]) -> Result<()> {
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.words.insert(id, (weight, bytes.as_slice()))?;
        Ok(())
    }

    fn add_shard(&mut self, shard: u64, rows: Vec<(Vec<u8>, u64)>) -> Result<()> {
        let mut changes = BTreeMap::new();
        for (row, (word, weight)) in rows.into_iter().enumerate() {
            if word.len() < 2 {
                continue;
            }
            let id = (shard, u32::try_from(row)?);
            let tokens: Vec<u32> = word.into_iter().map(u32::from).collect();
            for pair in pairs(&tokens, weight.into(), &mut changes) {
                self.postings.insert((pair, id), ())?;
            }
            self.store(id, weight, &tokens)?;
        }
        self.apply(changes)
    }

    // Consume one shard of the winning pair's posting list. No snapshot of
    // all matching words is needed, even for the most frequent pair.
    fn update_shard(&mut self, pair: Pair, token: u32) -> Result<usize> {
        let mut ids = Vec::new();
        for entry in self
            .postings
            .range((pair, (0, 0))..=(pair, (u64::MAX, u32::MAX)))?
        {
            let id = entry?.0.value().1;
            if ids.first().is_some_and(|first: &WordId| first.0 != id.0) {
                break;
            }
            ids.push(id);
        }
        let mut changes = BTreeMap::new();
        let mut visited = 0;
        for id in ids {
            let (weight, mut tokens) = {
                let record = self.words.get(id)?.ok_or("missing posting target")?;
                let (weight, data) = record.value();
                let tokens = data
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>();
                (weight, tokens)
            };
            visited += tokens.len();
            let old = pairs(&tokens, -i128::from(weight), &mut changes);
            merge(&mut tokens, pair, token);
            let new = pairs(&tokens, weight.into(), &mut changes);
            for &removed in old.difference(&new) {
                self.postings.remove((removed, id))?;
            }
            for &added in new.difference(&old) {
                self.postings.insert((added, id), ())?;
            }
            if tokens.len() == 1 {
                self.words.remove(id)?;
            } else {
                self.store(id, weight, &tokens)?;
            }
        }
        self.apply(changes)?;
        Ok(visited)
    }
}

// Count overlapping occurrences, but index each affected word only once.
fn pairs(tokens: &[u32], weight: i128, changes: &mut BTreeMap<Pair, i128>) -> BTreeSet<Pair> {
    tokens
        .windows(2)
        .map(|w| {
            let pair = (w[0], w[1]);
            *changes.entry(pair).or_default() += weight;
            pair
        })
        .collect()
}

fn merge(tokens: &mut Vec<u32>, pair: Pair, token: u32) {
    let (mut read, mut write) = (0, 0);
    while read < tokens.len() {
        if read + 1 < tokens.len() && (tokens[read], tokens[read + 1]) == pair {
            tokens[write] = token;
            read += 2;
        } else {
            tokens[write] = tokens[read];
            read += 1;
        }
        write += 1;
    }
    tokens.truncate(write);
}

fn train(py: Python<'_>, db: &Database, vocab_size: u32) -> PyResult<Vec<Pair>> {
    let mut merges = Vec::new();
    let mut active = None;
    while merges.len() < (vocab_size - 256) as usize {
        py.check_signals()?;
        py.detach(|| -> Result<()> {
            let tx = db.begin_write()?;
            {
                let mut index = Index::open(&tx)?;
                let mut updated = 0;
                // Bound dirty state on large merges and amortize commits on rare ones.
                while updated < 32768 && merges.len() < (vocab_size - 256) as usize {
                    let pair = match active {
                        Some(pair) => pair,
                        None => {
                            index
                                .ranking
                                .first()?
                                .ok_or("no more pairs available")?
                                .0
                                .value()
                                .1
                        }
                    };
                    let n = index.update_shard(pair, 256 + merges.len() as u32)?;
                    updated += n;
                    // All occurrences of the selected pair disappear from a processed
                    // shard. Never pick another winner until all shards have finished.
                    if index.counts.get(pair)?.is_none() {
                        merges.push(pair);
                        active = None;
                    } else if n == 0 {
                        return Err("pair count and postings disagree".into());
                    } else {
                        active = Some(pair);
                    }
                }
            }
            tx.commit()?;
            Ok(())
        })
        .map_err(error)?;
    }
    Ok(merges)
}

fn error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyfunction]
fn train_bpe(
    py: Python<'_>,
    batches: &Bound<'_, PyAny>,
    path: PathBuf,
    vocab_size: u32,
    cache_bytes: usize,
) -> PyResult<Vec<Pair>> {
    if vocab_size < 256 || cache_bytes == 0 {
        return Err(error("invalid vocabulary or cache size"));
    }
    std::fs::File::create_new(&path)?;
    let db = Database::builder()
        .set_cache_size(cache_bytes)
        .create(path)
        .map_err(error)?;
    for (shard, batch) in batches.try_iter()?.enumerate() {
        py.check_signals()?;
        let rows: Vec<(Vec<u8>, u64)> = batch?.extract()?;
        py.detach(|| -> Result<()> {
            let tx = db.begin_write()?;
            Index::open(&tx)?.add_shard(shard as u64, rows)?;
            tx.commit()?;
            Ok(())
        })
        .map_err(error)?;
    }
    train(py, &db, vocab_size)
}

#[pymodule]
fn gpt_lab_rust_bpe(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(train_bpe, module)?)?;
    Ok(())
}
