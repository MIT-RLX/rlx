// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Queries to entries: embed the query, find the entries it is nearest,
//! extract and check each one's parameters, and run the first entry whose
//! parameters check. Anything short of that is a [`Routed::Miss`], with the
//! reason, for the caller to hand to a large model.
//!
//! The router owns entries and their index, not models: the embedder, the
//! extractor and the [`Solver`] are lent per call (one model may be both
//! embedder and extractor).

use std::collections::{HashMap, VecDeque};

use anyhow::{Result, anyhow, bail, ensure};
use rlx_runtime::hnsw::Metric;
use rlx_runtime::model::Model;
use rlx_runtime::vector_index::VectorIndex;
use serde_json::{Value, json};

use crate::{AcceptModel, Entry, Extracted, IntentModel, Signals};

/// Runs an entry's program on parameters its schema admits.
pub trait Solver {
    fn solve(&mut self, entry: &Entry, params: &Value) -> Result<Value>;
}

impl<F: FnMut(&Entry, &Value) -> Result<Value>> Solver for F {
    fn solve(&mut self, entry: &Entry, params: &Value) -> Result<Value> {
        self(entry, params)
    }
}

#[derive(Debug, Clone)]
pub struct RouterConfig {
    /// Least cosine similarity of query to entry that is worth extracting
    /// for.
    pub min_score: f32,
    /// Most entries tried per query, nearest first.
    pub candidates: usize,
    /// Passed to the embedder's [`Model::embed`] (for entries and queries).
    pub embed_options: Value,
    /// Passed to [`extract`](fn@crate::extract::extract) (sampling; the format is always the schema).
    pub extract_options: Value,
    /// The extractor may refuse a query that asks something else (on): the
    /// `abstain` of [`extract`](fn@crate::extract::extract) where `extract_options` do not say. For an
    /// extractor trained on hard negatives (`sft::hard_negatives`); off for
    /// one that is not.
    pub abstain: bool,
    /// Show the extractor only this many of an entry's examples, those
    /// nearest the query by embedding (all by default).
    pub max_examples: Option<usize>,
    /// Route by tiers, cheapest first (on): a query's shape seen before,
    /// then words (BM25), then the embedding, then the extractor picking
    /// among the close candidates. Off: the embedding alone, as before.
    pub tiers: bool,
    /// Words decide when the top entry's BM25 score is at least
    /// `lexical_min` and the runner-up's at most `1 - lexical_margin` of it.
    pub lexical_min: f32,
    pub lexical_margin: f32,
    /// Seeded parses more the clear leader gets when its first fails
    /// (`candidates` of `extract`): its words were sure, the parse was not.
    pub leader_retries: u64,
    /// The embedding decides when the top entry clears `min_score` by
    /// `embed_margin` over the runner-up.
    pub embed_margin: f32,
    /// Close calls go to this many candidates (0: none; the candidates are
    /// tried in order).
    pub pick_from: usize,
    /// A close call verified (on): each candidate extracted, those whose
    /// parameters pass the schema, the entry's checks and its program and
    /// take something from the query ([`crate::check::grounding`]) kept —
    /// the one using most of the query's numbers is the answer (ties: the
    /// better scored), none is a rejection. Off: the extractor chooses
    /// first.
    pub verify_pick: bool,
    /// The words an entry's parameters choose among (its schema's string
    /// `enum`s) find it too.
    pub lexical_choices: bool,
    /// One score for every tier: each candidate of the words and the
    /// embedding extracted and solved, and the best by this score taken,
    /// from its threshold (below, rejected). Without it, each tier has its
    /// own rules.
    pub accept: Option<AcceptModel>,
    /// Candidates that are all verified (a close call's; with `accept`, those
    /// after the first) extracted in one batch
    /// ([`crate::extract_batch_with`]), for an extractor fine-tuned to write
    /// the schema unaided. Off: one by one.
    pub batch: bool,
    /// Which entry a query asks, learned from confirmed queries: it decides
    /// in place of the words and the embedding while it knows every entry the
    /// router holds (an entry added since is found as without it). An entry
    /// under `intent_min` is not tried, nor one that cannot take the query
    /// ([`Entry::can_take`]). Not with `accept`.
    pub intent: Option<IntentModel>,
    pub intent_min: f32,
    /// From here the learned intent is sure, and the extractor is not asked
    /// whether the query is the entry's (`abstain` is off for it).
    pub intent_sure: f32,
    /// With `verify_pick`, ties among the verified go to the extractor to
    /// choose by letter (off: the better scored wins).
    pub pick_ask: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            min_score: 0.75,
            candidates: 2,
            embed_options: json!({}),
            extract_options: json!({}),
            abstain: true,
            max_examples: None,
            tiers: true,
            lexical_min: 2.0,
            lexical_margin: 0.3,
            leader_retries: 3,
            embed_margin: 0.05,
            pick_from: 3,
            verify_pick: true,
            lexical_choices: false,
            accept: None,
            batch: false,
            intent: None,
            intent_min: 0.2,
            intent_sure: 0.5,
            pick_ask: false,
        }
    }
}

/// One entry tried for a query.
#[derive(Debug, Clone, PartialEq)]
pub struct Attempt {
    pub entry: String,
    pub score: f32,
    /// Why it did not answer (`None` for the entry that did).
    pub miss: Option<String>,
}

/// What routing gave.
#[derive(Debug, Clone, PartialEq)]
pub enum Routed {
    /// An entry answered.
    Hit {
        entry: String,
        score: f32,
        params: Value,
        answer: Value,
        /// The entries tried, this one last.
        attempts: Vec<Attempt>,
        /// What chose the entries tried.
        tier: Tier,
    },
    /// No entry answered: `nearest` is the best match even when under the
    /// bar, `attempts` the entries tried and why each missed.
    Miss {
        nearest: Option<(String, f32)>,
        attempts: Vec<Attempt>,
        tier: Tier,
    },
}

/// What decided a query's candidate entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier {
    /// A query of the same shape (its numbers masked) was answered before.
    Shape,
    /// What confirmed queries taught ([`RouterConfig::intent`]).
    Intent,
    /// Its words: one entry's BM25 score clearly ahead.
    Lexical,
    /// Its embedding: one entry clearly nearest.
    Embedding,
    /// A close call, the extractor choosing among the candidates.
    Pick,
    /// No entry: too far from all, or the pick said none.
    Rejected,
}

/// A query's candidate entries, best first, and how they were found.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranking {
    pub tier: Tier,
    pub candidates: Vec<(String, f32)>,
    /// The nearest entry by embedding, even under the bar (when embedded).
    pub nearest: Option<(String, f32)>,
    /// The query's vector, when the embedding was asked.
    pub query_vector: Option<Vec<f32>>,
}

impl Routed {
    pub fn is_hit(&self) -> bool {
        matches!(self, Self::Hit { .. })
    }
}

/// Entries and the index of their texts.
#[derive(Debug, Default)]
pub struct CacheRouter {
    config: RouterConfig,
    entries: Vec<Entry>,
    by_id: HashMap<String, usize>,
    /// Built at the first entry, at the embedder's width.
    index: Option<VectorIndex>,
    /// The entries' keys by their words.
    lexical: crate::lexical::LexicalIndex,
    /// Query shapes answered, and by which entry.
    shapes: std::sync::Mutex<HashMap<String, String>>,
}

impl CacheRouter {
    pub fn new(config: RouterConfig) -> Self {
        Self {
            config,
            ..Self::default()
        }
    }

    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    /// The options entries are extracted with.
    pub(crate) fn extract_options(&self) -> Value {
        let mut options = self.config.extract_options.clone();
        if options.is_null() {
            options = json!({});
        }
        if let Some(o) = options.as_object_mut() {
            o.entry("abstain").or_insert(json!(self.config.abstain));
        }
        options
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn entry(&self, id: &str) -> Option<&Entry> {
        self.by_id.get(id).map(|&i| &self.entries[i])
    }

    /// The index the entries' keys are in (none before the first entry).
    pub fn index(&self) -> Option<&VectorIndex> {
        self.index.as_ref()
    }

    /// Entry `id`'s key vectors, in [`Self::keys`] order.
    pub fn key_vectors(&self, id: &str) -> Vec<&[f32]> {
        let Some(index) = &self.index else {
            return Vec::new();
        };
        (0..index.len() as u32)
            .filter(|&v| index.label(v) == id)
            .map(|v| index.vector(v))
            .collect()
    }

    /// The texts an entry is found by: its template, its example queries
    /// and its [`Entry::wordings`].
    pub fn keys(entry: &Entry) -> Vec<&str> {
        std::iter::once(entry.template.as_str())
            .chain(entry.examples.iter().map(|e| e.query.as_str()))
            .chain(entry.wordings.iter().map(String::as_str))
            .collect()
    }

    /// Add `entry` (validated), its [`Self::keys`] embedded by `embedder`.
    /// An id already held is an error: entries are added, not replaced.
    pub fn add(&mut self, entry: Entry, embedder: &mut dyn Model) -> Result<()> {
        entry.validate()?;
        ensure!(
            !self.by_id.contains_key(&entry.id),
            "the cache already holds an entry `{}`",
            entry.id
        );
        let keys = Self::keys(&entry);
        let vectors = embedder.embed(&keys, &self.config.embed_options)?;
        self.add_embedded(entry, vectors)
    }

    /// [`Self::add`] with no embedder: the entry is found by its shape, its
    /// words, and the extractor's pick, not by an embedding.
    pub fn add_unembedded(&mut self, entry: Entry) -> Result<()> {
        entry.validate()?;
        ensure!(
            !self.by_id.contains_key(&entry.id),
            "the cache already holds an entry `{}`",
            entry.id
        );
        self.index_words(&entry);
        self.by_id.insert(entry.id.clone(), self.entries.len());
        self.entries.push(entry);
        Ok(())
    }

    /// `entry`'s texts into the lexical index.
    fn index_words(&mut self, entry: &Entry) {
        for key in Self::keys(entry) {
            self.lexical.add(&entry.id, key);
        }
        for (choice, names) in &entry.aliases {
            self.lexical.add_names(&entry.id, choice);
            for n in names {
                self.lexical.add_names(&entry.id, n);
            }
        }
        if self.config.lexical_choices {
            let mut choices = Vec::new();
            choices_in(&entry.params, &mut choices);
            if !choices.is_empty() {
                self.lexical.add(&entry.id, &choices.join(" "));
            }
        }
    }

    /// [`Self::add`] with the [`Self::keys`] already embedded, one vector
    /// each, in order (embedded in a batch elsewhere, or read back).
    pub fn add_embedded(&mut self, entry: Entry, vectors: Vec<Vec<f32>>) -> Result<()> {
        entry.validate()?;
        ensure!(
            !self.by_id.contains_key(&entry.id),
            "the cache already holds an entry `{}`",
            entry.id
        );
        let keys = Self::keys(&entry);
        ensure!(
            vectors.len() == keys.len(),
            "the embedder gave {} vectors for {} texts",
            vectors.len(),
            keys.len()
        );
        let dim = vectors[0].len();
        let index = self
            .index
            .get_or_insert_with(|| VectorIndex::new(dim, Metric::Cosine));
        // Check every width before inserting any, so a refusal adds nothing.
        for v in &vectors {
            ensure!(
                v.len() == index.dim(),
                "the embedder gave a {}-wide vector; the index holds {}-wide ones",
                v.len(),
                index.dim()
            );
        }
        for v in &vectors {
            index.insert(&entry.id, v)?;
        }
        self.index_words(&entry);
        self.by_id.insert(entry.id.clone(), self.entries.len());
        self.entries.push(entry);
        Ok(())
    }

    /// `query`, confirmed to ask entry `id` with answer `params` (by a person,
    /// a larger model, a second program: never by the route alone), kept as
    /// a text the entry is found by. A wording of a shape known for another
    /// entry is a conflict and stays out; so does one whose parameters the
    /// entry does not admit.
    pub fn learn(
        &mut self,
        id: &str,
        query: &str,
        params: &Value,
        embedder: Option<&mut dyn Model>,
    ) -> Result<Learned> {
        let &at = self
            .by_id
            .get(id)
            .ok_or_else(|| anyhow!("no entry `{id}`"))?;
        let entry = &self.entries[at];
        if let Err(why) = entry.schema()?.check(params) {
            return Ok(Learned::Refused(why));
        }
        if let Some(c) = entry.failed_check(params, query)? {
            return Ok(Learned::Refused(format!("check `{c}` fails")));
        }
        let shape = crate::lexical::shape(query);
        let of_shape = |e: &Entry| {
            Self::keys(e)
                .iter()
                .any(|k| crate::lexical::shape(k) == shape)
        };
        if let Some(other) = self.entries.iter().find(|e| e.id != id && of_shape(e)) {
            return Ok(Learned::Conflict(other.id.clone()));
        }
        if of_shape(entry) {
            return Ok(Learned::Known);
        }
        if let Some(index) = &mut self.index {
            let e =
                embedder.ok_or_else(|| anyhow!("an embedded router learns with its embedder"))?;
            let v = e
                .embed(&[query], &self.config.embed_options)?
                .pop()
                .ok_or_else(|| anyhow!("the embedder gave no vector"))?;
            index.insert(id, &v)?;
        }
        self.entries[at].wordings.push(query.to_string());
        self.lexical.add(id, query);
        Ok(Learned::Added)
    }

    /// Route `query`: the nearest entries scoring at least
    /// [`RouterConfig::min_score`], up to [`RouterConfig::candidates`] of
    /// them, each extracted by `extractor` and, once its parameters check,
    /// solved by `solver`. A solver error is that entry's miss, not the
    /// call's error: the query can still be answered elsewhere.
    pub fn route(
        &self,
        query: &str,
        embedder: &mut dyn Model,
        extractor: &mut dyn Model,
        solver: &mut dyn Solver,
    ) -> Result<Routed> {
        self.route_with(query, Some(embedder), extractor, solver)
    }

    /// [`Self::route`] with the embedding optional: without one, the shape,
    /// the words and the verified close call decide.
    pub fn route_with(
        &self,
        query: &str,
        mut embedder: Option<&mut dyn Model>,
        extractor: &mut dyn Model,
        solver: &mut dyn Solver,
    ) -> Result<Routed> {
        if let Some(accept) = &self.config.accept {
            return self.route_accepted(accept, query, embedder, extractor, solver);
        }
        let c = &self.config;
        let mut attempts = Vec::new();
        let mut ranking = self.rank_inner(
            query,
            embedder.as_deref_mut(),
            Some(&mut *extractor),
            true,
            true,
        )?;
        if ranking.tier == Tier::Shape {
            let (id, score) = ranking.candidates[0].clone();
            match self.try_entry(&id, score, query, None, extractor, solver, &mut attempts)? {
                Some((params, answer)) => {
                    return Ok(Routed::Hit {
                        entry: id,
                        score,
                        params,
                        answer,
                        attempts,
                        tier: Tier::Shape,
                    });
                }
                // The shape's entry no longer answers it: forget the shape,
                // and rank the query as new.
                None => {
                    self.shapes_mut().remove(&crate::lexical::shape(query));
                    ranking = self.rank_inner(
                        query,
                        embedder.as_deref_mut(),
                        Some(&mut *extractor),
                        false,
                        true,
                    )?;
                }
            }
        }
        if ranking.tier == Tier::Lexical
            && let Some(hit) =
                self.route_in_order(&ranking, query, extractor, solver, &mut attempts)?
        {
            return Ok(hit);
        }
        // The words were sure and wrong: the embedder's turn, with what was
        // tried left out.
        if ranking.tier == Tier::Lexical && c.tiers && c.candidates > 1 && embedder.is_some() {
            let mut next = self.rank_inner(query, embedder, Some(&mut *extractor), false, false)?;
            next.candidates
                .retain(|(id, _)| !attempts.iter().any(|a| a.entry == *id));
            ranking = next;
        } else if ranking.tier == Tier::Lexical {
            return Ok(Routed::Miss {
                nearest: ranking.nearest,
                attempts,
                tier: Tier::Lexical,
            });
        }
        let tier = ranking.tier;
        if tier == Tier::Pick && c.verify_pick {
            let mut verified = Vec::new();
            let q = ranking.query_vector.as_deref();
            let pool = &ranking.candidates;
            let mut ahead = self.extract_ahead(pool, query, q, extractor)?;
            for (id, score) in pool {
                let got = match ahead.pop_front() {
                    Some(e) => self.settle(id, *score, query, e, solver, &mut attempts)?,
                    None => {
                        self.try_entry(id, *score, query, q, extractor, solver, &mut attempts)?
                    }
                };
                if let Some(got) = got {
                    let (_, coverage) = crate::check::grounding(&got.0, query);
                    verified.push((id.clone(), *score, got, coverage));
                }
            }
            // Most of the query's numbers used first; ties in the
            // candidates' order (their scores).
            verified.sort_by(|a, b| b.3.total_cmp(&a.3));
            let top = verified.first().map(|v| v.3);
            let tied = verified.iter().filter(|v| Some(v.3) == top).count();
            let chosen = match verified.len() {
                0 => None,
                _ if tied < 2 || !c.pick_ask => Some(0),
                _ => {
                    let pool: Vec<(String, f32)> = verified
                        .iter()
                        .take(tied)
                        .map(|(id, s, _, _)| (id.clone(), *s))
                        .collect();
                    // The extractor's choice among the tied, else the best
                    // scored.
                    let pick = self.pick(extractor, query, &pool)?;
                    Some(
                        pick.and_then(|id| verified.iter().position(|v| v.0 == id))
                            .unwrap_or(0),
                    )
                }
            };
            return Ok(match chosen {
                Some(i) => {
                    let (entry, score, (params, answer), _) = verified.swap_remove(i);
                    Routed::Hit {
                        entry,
                        score,
                        params,
                        answer,
                        attempts,
                        tier: Tier::Pick,
                    }
                }
                None => Routed::Miss {
                    nearest: ranking.nearest,
                    attempts,
                    tier: Tier::Rejected,
                },
            });
        }
        if let Some(hit) = self.route_in_order(&ranking, query, extractor, solver, &mut attempts)? {
            return Ok(hit);
        }
        Ok(Routed::Miss {
            nearest: ranking.nearest,
            attempts,
            tier,
        })
    }

    /// Every entry the words or the embedding put forward for `query`,
    /// extracted and solved: those that answer, with their [`Signals`], in
    /// the order tried. `done` is shown each; true ends the search.
    pub fn verified<'m>(
        &self,
        query: &str,
        mut embedder: Option<&mut (dyn Model + 'm)>,
        extractor: &mut dyn Model,
        solver: &mut dyn Solver,
        only: Option<&str>,
        attempts: &mut Vec<Attempt>,
        done: &mut dyn FnMut(&Signals) -> bool,
    ) -> Result<Vec<Verified>> {
        let c = &self.config;
        let lex = self.lexical.scores(query);
        let mut vector = None;
        let mut emb: Vec<(String, f32)> = Vec::new();
        if let (Some(e), Some(index)) = (embedder.as_deref_mut(), &self.index) {
            let q = e
                .embed(&[query], &c.embed_options)?
                .pop()
                .ok_or_else(|| anyhow!("the embedder gave no vector"))?;
            emb = index
                .best_labels(&q, c.pick_from.max(8), f32::NEG_INFINITY)?
                .into_iter()
                .map(|h| (h.label.to_string(), h.score))
                .collect();
            vector = Some(q);
        }
        let pool: Vec<(String, f32)> = match only {
            Some(id) => vec![(id.to_string(), 1.0)],
            None => fuse(&[&lex, &emb], c.pick_from, &|_| true),
        };
        // A score and its lead over the best other entry's.
        let lead = |list: &[(String, f32)], id: &str| {
            let of = |x: Option<&(String, f32)>| x.map_or(0.0, |x| x.1);
            let own = of(list.iter().find(|x| x.0 == id));
            (own, own - of(list.iter().find(|x| x.0 != id)))
        };
        let numbers = crate::check::query_numbers(query).len().min(4) as f32;
        let mut out: Vec<Verified> = Vec::new();
        let mut ahead = VecDeque::new();
        for (at, (id, score)) in pool.iter().enumerate() {
            let q = vector.as_deref();
            // The first may end the search: the rest go together after it.
            if at == 1 {
                ahead = self.extract_ahead(&pool[1..], query, q, extractor)?;
            }
            let retries = if at == 0 { c.leader_retries } else { 0 };
            let got = match ahead.pop_front() {
                Some(e) => self.settle(id, *score, query, e, solver, attempts)?,
                None => {
                    self.try_entry_with(id, *score, query, q, retries, extractor, solver, attempts)?
                }
            };
            let Some((params, answer)) = got else {
                continue;
            };
            let entry = self.entry(id).expect("ranked labels are entry ids");
            let (lexical, lexical_lead) = lead(&lex, id);
            let (cosine, cosine_lead) = lead(&emb, id);
            // A model that scores no text leaves these 0.
            let (likelihood, gain) =
                crate::accept::likelihood(extractor, entry, query, &params).unwrap_or_default();
            let mut round_trip = 0.0;
            if let (Some(e), Some(q)) = (embedder.as_deref_mut(), &vector) {
                let said = entry.fill(&params);
                let v = e.embed(&[said.as_str()], &c.embed_options)?;
                round_trip = v.first().map_or(0.0, |v| cosine_of(v, q));
            }
            let signals = Signals {
                lexical,
                lexical_lead,
                cosine,
                cosine_lead,
                coverage: crate::check::grounding(&params, query).1 as f32,
                numbers,
                likelihood,
                gain,
                round_trip,
            };
            out.push(Verified {
                entry: id.clone(),
                score: *score,
                params,
                answer,
                signals,
            });
            if done(&signals) {
                break;
            }
        }
        Ok(out)
    }

    fn route_accepted(
        &self,
        accept: &AcceptModel,
        query: &str,
        mut embedder: Option<&mut dyn Model>,
        extractor: &mut dyn Model,
        solver: &mut dyn Solver,
    ) -> Result<Routed> {
        let shape = crate::lexical::shape(query);
        let mut attempts = Vec::new();
        let seen = self.shapes_mut().get(&shape).cloned();
        for only in [seen.as_deref(), None] {
            if only.is_none() && seen.is_some() {
                // Its entry no longer answers: forget the shape.
                self.shapes_mut().remove(&shape);
            }
            let found = self.verified(
                query,
                embedder.as_deref_mut(),
                extractor,
                solver,
                only,
                &mut attempts,
                &mut |s| accept.score(s) >= accept.sure,
            )?;
            let best = found
                .into_iter()
                .map(|v| (accept.score(&v.signals), v))
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .filter(|(p, _)| *p >= accept.threshold);
            if let Some((p, v)) = best {
                if p >= accept.sure && only.is_none() {
                    self.shapes_mut().insert(shape.clone(), v.entry.clone());
                }
                return Ok(Routed::Hit {
                    entry: v.entry,
                    score: p,
                    params: v.params,
                    answer: v.answer,
                    attempts,
                    tier: if only.is_some() {
                        Tier::Shape
                    } else {
                        Tier::Pick
                    },
                });
            }
            if only.is_none() {
                break;
            }
        }
        Ok(Routed::Miss {
            nearest: None,
            attempts,
            tier: Tier::Rejected,
        })
    }

    /// `ranking`'s candidates tried in order, the first that answers; `None`
    /// (why in `attempts`) when none does.
    fn route_in_order(
        &self,
        ranking: &Ranking,
        query: &str,
        extractor: &mut dyn Model,
        solver: &mut dyn Solver,
        attempts: &mut Vec<Attempt>,
    ) -> Result<Option<Routed>> {
        let (c, tier) = (&self.config, ranking.tier);
        for (at, (id, score)) in ranking.candidates.iter().enumerate() {
            let q = ranking.query_vector.as_deref();
            // After a clear leader by words, only an entry the words also
            // find, whose parameters take all the query's numbers.
            let fallback = tier == Tier::Lexical && c.tiers && at > 0;
            if fallback && *score < c.lexical_min {
                break;
            }
            let retries = if at == 0 && c.tiers {
                c.leader_retries
            } else {
                0
            };
            let sure = tier == Tier::Intent && *score >= c.intent_sure;
            if let Some((params, answer)) = self.try_entry_sure(
                id, *score, query, q, retries, sure, extractor, solver, attempts,
            )? {
                if fallback && crate::check::grounding(&params, query).1 < 1.0 {
                    if let Some(a) = attempts.last_mut() {
                        a.miss = Some("a fallback leaving numbers of the query unused".into());
                    }
                    continue;
                }
                // Remembered only when the words or the embedding were sure:
                // a pick's answer is a guess another query of the shape
                // would repeat.
                if c.tiers && matches!(tier, Tier::Lexical | Tier::Embedding) {
                    self.shapes_mut()
                        .insert(crate::lexical::shape(query), id.clone());
                }
                return Ok(Some(Routed::Hit {
                    entry: id.clone(),
                    score: *score,
                    params,
                    answer,
                    attempts: std::mem::take(attempts),
                    tier,
                }));
            }
        }
        Ok(None)
    }

    fn shapes_mut(&self) -> std::sync::MutexGuard<'_, HashMap<String, String>> {
        self.shapes.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_entry(
        &self,
        id: &str,
        score: f32,
        query: &str,
        query_vector: Option<&[f32]>,
        extractor: &mut dyn Model,
        solver: &mut dyn Solver,
        attempts: &mut Vec<Attempt>,
    ) -> Result<Option<(Value, Value)>> {
        self.try_entry_with(
            id,
            score,
            query,
            query_vector,
            0,
            extractor,
            solver,
            attempts,
        )
    }

    /// `query` extracted for entry `id` (with `retries` seeded parses after
    /// one that fails) and solved: its parameters and answer, or `None` with
    /// the reason in `attempts`.
    #[allow(clippy::too_many_arguments)]
    fn try_entry_with(
        &self,
        id: &str,
        score: f32,
        query: &str,
        query_vector: Option<&[f32]>,
        retries: u64,
        extractor: &mut dyn Model,
        solver: &mut dyn Solver,
        attempts: &mut Vec<Attempt>,
    ) -> Result<Option<(Value, Value)>> {
        self.try_entry_sure(
            id,
            score,
            query,
            query_vector,
            retries,
            false,
            extractor,
            solver,
            attempts,
        )
    }

    /// [`Self::try_entry_with`]; with `sure`, the extractor may not refuse.
    #[allow(clippy::too_many_arguments)]
    fn try_entry_sure(
        &self,
        id: &str,
        score: f32,
        query: &str,
        query_vector: Option<&[f32]>,
        retries: u64,
        sure: bool,
        extractor: &mut dyn Model,
        solver: &mut dyn Solver,
        attempts: &mut Vec<Attempt>,
    ) -> Result<Option<(Value, Value)>> {
        let entry = self.entry(id).expect("ranked labels are entry ids");
        let shown = self.shown(entry, query, query_vector);
        let mut options = self.extract_options();
        if sure {
            options["abstain"] = json!(false);
        }
        if retries > 0 {
            let asked = options.get("candidates").and_then(Value::as_u64);
            options["candidates"] = json!(asked.unwrap_or(1).max(1 + retries));
        }
        let got = crate::extract_with(extractor, entry, query, shown.as_deref(), &options)?;
        self.settle(id, score, query, got, solver, attempts)
    }

    /// The examples of `entry` the extractor is shown (`None`: all).
    fn shown<'e>(
        &self,
        entry: &'e Entry,
        query: &str,
        query_vector: Option<&[f32]>,
    ) -> Option<Vec<&'e crate::Example>> {
        match query_vector {
            Some(q) => self.nearest_examples(entry, q),
            None => self
                .config
                .max_examples
                .filter(|&k| entry.examples.len() > k)
                .map(|k| entry.nearest_examples(query, k)),
        }
    }

    /// With [`RouterConfig::batch`], what `query` gives for each of `pool`,
    /// in order, extracted together; else nothing.
    fn extract_ahead(
        &self,
        pool: &[(String, f32)],
        query: &str,
        query_vector: Option<&[f32]>,
        extractor: &mut dyn Model,
    ) -> Result<VecDeque<Extracted>> {
        if !self.config.batch || pool.len() < 2 {
            return Ok(VecDeque::new());
        }
        let asked: Vec<_> = pool
            .iter()
            .map(|(id, _)| {
                let entry = self.entry(id).expect("ranked labels are entry ids");
                (entry, self.shown(entry, query, query_vector))
            })
            .collect();
        let options = self.extract_options();
        Ok(crate::extract_batch_with(extractor, &asked, query, &options)?.into())
    }

    /// What extraction gave for entry `id`, checked against the query and
    /// solved: as [`Self::try_entry_with`].
    fn settle(
        &self,
        id: &str,
        score: f32,
        query: &str,
        extracted: Extracted,
        solver: &mut dyn Solver,
        attempts: &mut Vec<Attempt>,
    ) -> Result<Option<(Value, Value)>> {
        let entry = self.entry(id).expect("ranked labels are entry ids");
        let mut miss = |why: String| {
            attempts.push(Attempt {
                entry: entry.id.clone(),
                score,
                miss: Some(why),
            });
            Ok(None)
        };
        let params = match extracted {
            Extracted::Params(p) => p,
            Extracted::Miss { reason, .. } => return miss(format!("extraction: {reason}")),
        };
        // Constrained decoding always gives parameters: ones that take
        // nothing from the query answer some other question.
        if !crate::check::grounding(&params, query).0 && !entry.names_a_choice(&params, query) {
            return miss("its parameters take nothing from the query".into());
        }
        if crate::check::repeats_a_number(&params, query, &entry.params) {
            return miss("a number of the query fills two parameters".into());
        }
        match solver.solve(entry, &params) {
            Ok(answer) => {
                attempts.push(Attempt {
                    entry: entry.id.clone(),
                    score,
                    miss: None,
                });
                Ok(Some((params, answer)))
            }
            Err(e) => miss(format!("program `{}`: {e:#}", entry.program)),
        }
    }

    /// The entries to try for `query`, best first, cheapest tier first: its
    /// shape answered before; its words, when one entry is clearly ahead;
    /// its embedding (with `embedder`), when one is clearly nearest; else
    /// `picker` (an extractor) choosing among the close candidates, or none.
    /// With [`RouterConfig::tiers`] off: the embedding alone.
    pub fn rank(
        &self,
        query: &str,
        embedder: Option<&mut dyn Model>,
        picker: Option<&mut dyn Model>,
    ) -> Result<Ranking> {
        self.rank_inner(query, embedder, picker, true, true)
    }

    /// [`Self::rank`]; `shapes` or `words` false skips that tier. With
    /// [`RouterConfig::verify_pick`], a close call is [`Tier::Pick`] with
    /// its candidates, unverified (routing verifies them), `picker` unused.
    fn rank_inner<'m>(
        &self,
        query: &str,
        embedder: Option<&mut (dyn Model + 'm)>,
        picker: Option<&mut dyn Model>,
        shapes: bool,
        words: bool,
    ) -> Result<Ranking> {
        let c = &self.config;
        let ranking = |tier, candidates| Ranking {
            tier,
            candidates,
            nearest: None,
            query_vector: None,
        };
        if c.tiers && shapes {
            let seen = self
                .shapes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&crate::lexical::shape(query))
                .cloned();
            if let Some(id) = seen {
                return Ok(ranking(Tier::Shape, vec![(id, 1.0)]));
            }
        }
        if let Some(intent) = &c.intent
            && self.entries.iter().all(|e| intent.knows(&e.id))
        {
            let candidates = self.intended(intent, query);
            let tier = if candidates.is_empty() {
                Tier::Rejected
            } else {
                Tier::Intent
            };
            return Ok(ranking(tier, candidates));
        }
        let lex = self.lexical.scores(query);
        let top = |v: &[(String, f32)]| v.first().map_or(0.0, |x| x.1);
        let second = |v: &[(String, f32)]| v.get(1).map_or(0.0, |x| x.1);
        if c.tiers
            && words
            && top(&lex) >= c.lexical_min
            && second(&lex) <= (1.0 - c.lexical_margin) * top(&lex)
        {
            // The runners-up sharing any word stay as fallbacks, tried when
            // the leader's extraction or program misses.
            let cands = lex
                .iter()
                .filter(|(_, s)| *s > 0.0)
                .take(c.candidates)
                .cloned()
                .collect();
            return Ok(ranking(Tier::Lexical, cands));
        }
        let mut emb: Vec<(String, f32)> = Vec::new();
        let mut query_vector = None;
        let mut nearest = None;
        if let (Some(embedder), Some(index)) = (embedder, &self.index) {
            let q = embedder
                .embed(&[query], &c.embed_options)?
                .pop()
                .ok_or_else(|| anyhow!("the embedder gave no vector"))?;
            emb = index
                .best_labels(&q, c.candidates.max(c.pick_from).max(8), f32::NEG_INFINITY)?
                .into_iter()
                .map(|h| (h.label.to_string(), h.score))
                .collect();
            nearest = emb.first().cloned();
            query_vector = Some(q);
        }
        let above: Vec<(String, f32)> = emb
            .iter()
            .filter(|(_, s)| *s >= c.min_score)
            .cloned()
            .collect();
        let clear = top(&above) >= c.min_score && top(&emb) - second(&emb) >= c.embed_margin;
        if !c.tiers || clear {
            let tier = if above.is_empty() {
                Tier::Rejected
            } else {
                Tier::Embedding
            };
            return Ok(Ranking {
                tier,
                candidates: above.into_iter().take(c.candidates).collect(),
                nearest,
                query_vector,
            });
        }
        // A close call: the candidates either tier finds at all, by their
        // ranks in both (the scores are not on one scale). With an embedder,
        // one it finds nowhere near is only sharing a word.
        // (The floor is a margin lower for one the words find too.)
        let near = |id: &str| {
            query_vector.is_none()
                || emb
                    .iter()
                    .any(|(e, s)| e == id && *s >= c.min_score - c.embed_margin)
        };
        let pool = fuse(&[&lex, &above], c.pick_from, &near);
        let with = |tier, candidates| Ranking {
            tier,
            candidates,
            nearest: nearest.clone(),
            query_vector: query_vector.clone(),
        };
        if pool.is_empty() {
            return Ok(with(Tier::Rejected, Vec::new()));
        }
        if c.verify_pick && c.pick_from > 0 {
            return Ok(with(
                Tier::Pick,
                pool.into_iter().take(c.pick_from).collect(),
            ));
        }
        match picker {
            Some(model) if c.pick_from > 0 => {
                let pool: Vec<(String, f32)> = pool.into_iter().take(c.pick_from).collect();
                Ok(match self.pick(model, query, &pool)? {
                    Some(id) => {
                        let s = pool.iter().find(|(p, _)| *p == id).map_or(0.0, |x| x.1);
                        with(Tier::Pick, vec![(id, s)])
                    }
                    None => with(Tier::Rejected, Vec::new()),
                })
            }
            _ => {
                let tier = if query_vector.is_some() {
                    Tier::Embedding
                } else {
                    Tier::Lexical
                };
                Ok(with(tier, pool.into_iter().take(c.candidates).collect()))
            }
        }
    }

    /// The entries `intent` gives `query` that can take it, best first.
    fn intended(&self, intent: &IntentModel, query: &str) -> Vec<(String, f32)> {
        let mut scores = intent.scores(query);
        scores.retain(|(id, s)| {
            *s >= self.config.intent_min && self.entry(id).is_some_and(|e| e.can_take(query))
        });
        scores.truncate(self.config.candidates);
        scores
    }

    /// The extractor choosing which of `pool` the query asks, or none:
    /// decoding kept to their ids and `none`.
    fn pick(
        &self,
        model: &mut dyn Model,
        query: &str,
        pool: &[(String, f32)],
    ) -> Result<Option<String>> {
        // Lettered options, not ids: a small model choosing among ids leant
        // to one whatever the query (4 of 16 right, Qwen3-0.6B).
        let one = |s: &str| s.replace(['\n', '\r'], " ");
        let letter = |i: usize| ((b'A' + i as u8) as char).to_string();
        let mut prompt = String::from(
            "Which problem does the query ask? Answer with its letter, or \"none\" if it asks none of them.\n",
        );
        for (i, (id, _)) in pool.iter().enumerate() {
            let e = self.entry(id).expect("ranked labels are entry ids");
            prompt += &format!("\n{}: {}\n", letter(i), one(&e.template));
            for x in e.examples.iter().take(2) {
                prompt += &format!("   e.g. {}\n", one(&x.query));
            }
        }
        prompt += &format!("\nQuery: {}\nJSON: ", one(query));
        let mut ids: Vec<Value> = (0..pool.len()).map(|i| json!(letter(i))).collect();
        ids.push(json!("none"));
        let schema = json!({"type": "object", "properties": {"entry": {"enum": ids}}, "required": ["entry"]});
        let text = model.generate_text(
            &prompt,
            &json!({"temperature": 0.0, "max_tokens": 48,
                    "response_format": {"type": "json_schema", "json_schema": {"name": "pick", "schema": schema}}}),
        )?;
        let v: Value = serde_json::from_str(text.trim()).unwrap_or(Value::Null);
        Ok(v.get("entry")
            .and_then(Value::as_str)
            .filter(|l| *l != "none")
            .and_then(|l| l.bytes().next())
            .and_then(|b| pool.get((b - b'A') as usize))
            .map(|(id, _)| id.clone()))
    }

    /// `entry`'s examples nearest the query vector `q`, when
    /// [`RouterConfig::max_examples`] asks for fewer than it has: its keys
    /// past the template are its examples, in order.
    fn nearest_examples<'e>(&self, entry: &'e Entry, q: &[f32]) -> Option<Vec<&'e crate::Example>> {
        let k = self.config.max_examples?;
        if entry.examples.len() <= k {
            return None;
        }
        let cos = |v: &[f32]| {
            let dot: f32 = v.iter().zip(q).map(|(a, b)| a * b).sum();
            let n = |x: &[f32]| x.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
            dot / (n(v) * n(q))
        };
        let keys = self.key_vectors(&entry.id);
        let mut scored: Vec<(usize, f32)> = keys
            .iter()
            .skip(1)
            .take(entry.examples.len())
            .enumerate()
            .map(|(i, v)| (i, cos(v)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        Some(
            scored
                .iter()
                .take(k)
                .map(|&(i, _)| &entry.examples[i])
                .collect(),
        )
    }

    /// How near `query` is to entry `id` (its best key's cosine score),
    /// whatever else is nearer; none for an id the router does not hold.
    pub fn score(&self, query: &str, embedder: &mut dyn Model, id: &str) -> Result<Option<f32>> {
        let Some(index) = &self.index else {
            return Ok(None);
        };
        let q = embedder
            .embed(&[query], &self.config.embed_options)?
            .pop()
            .ok_or_else(|| anyhow!("the embedder gave no vector"))?;
        Ok(index.label_score(&q, id)?.map(|h| h.score))
    }

    /// The router as its entries and its index's bytes
    /// ([`VectorIndex::to_bytes`]): kept, it loads with
    /// [`Self::from_parts`] without embedding anything again.
    pub fn to_parts(&self) -> (Vec<Entry>, Vec<u8>) {
        let bytes = self
            .index
            .as_ref()
            .map(|i| i.to_bytes())
            .unwrap_or_default();
        (self.entries.clone(), bytes)
    }

    /// Read back [`Self::to_parts`]: every entry validated, and the index's
    /// labels exactly the entries' ids.
    pub fn from_parts(entries: Vec<Entry>, index: &[u8], config: RouterConfig) -> Result<Self> {
        let mut router = Self::new(config);
        for entry in entries {
            entry.validate()?;
            ensure!(
                !router.by_id.contains_key(&entry.id),
                "two entries `{}`",
                entry.id
            );
            router.index_words(&entry);
            router.by_id.insert(entry.id.clone(), router.entries.len());
            router.entries.push(entry);
        }
        if index.is_empty() {
            ensure!(router.entries.is_empty(), "entries with no index");
            return Ok(router);
        }
        let index = VectorIndex::from_bytes(index)?;
        ensure!(
            index.metric() == Metric::Cosine,
            "the index is not cosine-scored"
        );
        let mut indexed = vec![false; router.entries.len()];
        for id in 0..index.len() as u32 {
            match router.by_id.get(index.label(id)) {
                Some(&i) => indexed[i] = true,
                None => bail!("the index holds `{}`, which no entry is", index.label(id)),
            }
        }
        if let Some(i) = indexed.iter().position(|&x| !x) {
            bail!("entry `{}` is not in the index", router.entries[i].id);
        }
        router.index = Some(index);
        Ok(router)
    }
}

/// What [`CacheRouter::learn`] did with a wording.
#[derive(Debug, Clone, PartialEq)]
pub enum Learned {
    Added,
    /// Its shape is already one of the entry's.
    Known,
    /// Its shape is this other entry's.
    Conflict(String),
    /// Its parameters are not the entry's, and why.
    Refused(String),
}

/// A candidate that answers, and what is known of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Verified {
    pub entry: String,
    pub score: f32,
    pub params: Value,
    pub answer: Value,
    pub signals: Signals,
}

fn cosine_of(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    dot / (n(a) * n(b))
}

/// The first `k` of each list (positive scores, `keep` of the label) by
/// their ranks in all: the scores are not on one scale.
fn fuse(lists: &[&[(String, f32)]], k: usize, keep: &dyn Fn(&str) -> bool) -> Vec<(String, f32)> {
    let mut pool: Vec<(String, f32, f32)> = Vec::new();
    for list in lists {
        let found = list.iter().filter(|(id, s)| *s > 0.0 && keep(id));
        for (rank, (id, s)) in found.take(k).enumerate() {
            let fused = 1.0 / (RANK_K + rank as f32);
            match pool.iter_mut().find(|p| p.0 == *id) {
                Some(p) => p.2 += fused,
                None => pool.push((id.clone(), *s, fused)),
            }
        }
    }
    pool.sort_by(|a, b| b.2.total_cmp(&a.2));
    pool.into_iter().map(|(id, s, _)| (id, s)).collect()
}

/// Reciprocal-rank fusion's constant.
const RANK_K: f32 = 10.0;

/// The strings of `schema`'s `enum`s, at any depth.
pub(crate) fn choices_in<'v>(schema: &'v Value, out: &mut Vec<&'v str>) {
    match schema {
        Value::Object(o) => {
            for (k, v) in o {
                match v {
                    Value::Array(a) if k == "enum" => {
                        for s in a.iter().filter_map(Value::as_str) {
                            if !out.contains(&s) {
                                out.push(s);
                            }
                        }
                    }
                    _ => choices_in(v, out),
                }
            }
        }
        Value::Array(a) => a.iter().for_each(|v| choices_in(v, out)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{BagOfWords, answering, entries};

    fn router(config: RouterConfig) -> CacheRouter {
        let mut r = CacheRouter::new(config);
        for e in entries() {
            r.add(e, &mut BagOfWords).unwrap();
        }
        r
    }

    /// Echoes which program ran on what.
    fn echo(entry: &Entry, params: &Value) -> Result<Value> {
        Ok(json!({"program": entry.program, "params": params}))
    }

    #[test]
    fn a_query_of_a_known_class_is_answered_by_its_entry() {
        let r = router(RouterConfig {
            min_score: 0.5,
            ..RouterConfig::default()
        });
        let q = "convert 12 mi to km";
        let mut lm = answering(&[("convert", q, r#"{"value": 12, "from": "mi", "to": "km"}"#)]);
        let got = r.route(q, &mut BagOfWords, lm.as_mut(), &mut echo).unwrap();
        let Routed::Hit {
            entry,
            params,
            answer,
            attempts,
            ..
        } = got
        else {
            panic!("{got:?}");
        };
        assert_eq!(entry, "units.length");
        assert_eq!(params, json!({"value": 12, "from": "mi", "to": "km"}));
        assert_eq!(answer["program"], "convert_length");
        assert_eq!(attempts.len(), 1);
    }

    /// What was learned outranks the words; an entry it does not know sends
    /// queries back to them.
    #[test]
    fn a_learned_intent_decides() {
        let confirmed: Vec<(String, String)> = (0..4)
            .map(|i| {
                (
                    "stats.sample_size".into(),
                    format!("convert {i} km whatever"),
                )
            })
            .collect();
        let intent = IntentModel::fit(&entries(), &confirmed, &[]).unwrap();
        let config = RouterConfig {
            intent: Some(intent),
            ..RouterConfig::default()
        };
        let r = router(config.clone());
        let q = "convert 9 km whatever";
        let got = r.rank(q, Some(&mut BagOfWords), None).unwrap();
        assert_eq!(got.tier, Tier::Intent);
        assert_eq!(got.candidates[0].0, "stats.sample_size");
        let mut r = router(config);
        let mut other = entries()[0].clone();
        other.id = "units.other".into();
        r.add(other, &mut BagOfWords).unwrap();
        let got = r.rank(q, Some(&mut BagOfWords), None).unwrap();
        assert_ne!(got.tier, Tier::Intent);
    }

    #[test]
    fn an_unrelated_query_misses_without_extracting() {
        let r = router(RouterConfig {
            min_score: 0.5,
            ..RouterConfig::default()
        });
        let mut lm = answering(&[]);
        let mut never = |_: &Entry, _: &Value| -> Result<Value> { panic!("nothing to solve") };
        let got = r
            .route(
                "write a poem about autumn leaves",
                &mut BagOfWords,
                lm.as_mut(),
                &mut never,
            )
            .unwrap();
        let Routed::Miss {
            nearest, attempts, ..
        } = got
        else {
            panic!("{got:?}");
        };
        assert!(attempts.is_empty());
        assert!(nearest.is_some_and(|(_, s)| s < 0.5));
    }

    /// The nearest entry's extraction misses (the extractor knows no answer
    /// for it), so the next candidate is tried; with one candidate only, the
    /// query misses with the reason.
    #[test]
    fn a_failed_extraction_falls_to_the_next_candidate() {
        let q = "convert 0.4 km to mi, participants at power 0.9";
        let mut lm = answering(&[("participants", q, r#"{"d": 0.4, "power": 0.9}"#)]);
        let r = router(RouterConfig {
            min_score: 0.1,
            candidates: 2,
            extract_options: json!({"max_tokens": 48}),
            ..RouterConfig::default()
        });
        // Conversion is nearest, and its extraction runs out of tokens.
        let got = r.route(q, &mut BagOfWords, lm.as_mut(), &mut echo).unwrap();
        let Routed::Hit {
            entry, attempts, ..
        } = got
        else {
            panic!("{got:?}");
        };
        assert_eq!(entry, "stats.sample_size");
        assert_eq!(attempts.len(), 2, "{attempts:?}");
        assert_eq!(attempts[0].entry, "units.length");
        assert!(attempts[0].miss.as_ref().unwrap().starts_with("extraction"));
        assert!(attempts[0].score > attempts[1].score);
        let mut lm = answering(&[]);
        let one = router(RouterConfig {
            min_score: 0.1,
            candidates: 1,
            extract_options: json!({"max_tokens": 48}),
            ..RouterConfig::default()
        });
        let got = one
            .route(q, &mut BagOfWords, lm.as_mut(), &mut echo)
            .unwrap();
        let Routed::Miss { attempts, .. } = got else {
            panic!("{got:?}");
        };
        assert_eq!(attempts.len(), 1);
        assert!(
            attempts[0]
                .miss
                .as_ref()
                .unwrap()
                .contains("not one whole JSON value")
        );
    }

    #[test]
    fn a_program_error_is_a_miss_with_its_reason() {
        let r = router(RouterConfig {
            min_score: 0.5,
            candidates: 1,
            ..RouterConfig::default()
        });
        let q = "convert 3 m to km";
        let mut lm = answering(&[("convert", q, r#"{"value": 3, "from": "m", "to": "km"}"#)]);
        let mut broken = |_: &Entry, _: &Value| -> Result<Value> { Err(anyhow!("no unit table")) };
        let got = r
            .route(q, &mut BagOfWords, lm.as_mut(), &mut broken)
            .unwrap();
        let Routed::Miss { attempts, .. } = got else {
            panic!("{got:?}");
        };
        assert_eq!(
            attempts[0].miss.as_deref(),
            Some("program `convert_length`: no unit table")
        );
    }

    fn tier(r: &Routed) -> Tier {
        match r {
            Routed::Hit { tier, .. } | Routed::Miss { tier, .. } => *tier,
        }
    }

    /// Words decide a clear query with no embedding; the same question of
    /// other numbers then goes by its shape; with tiers off, the embedding
    /// decides as before.
    #[test]
    fn the_cheapest_tier_that_is_sure_decides() {
        let r = router(RouterConfig {
            min_score: 0.5,
            ..RouterConfig::default()
        });
        let q = "convert 12 mi to km";
        let a = r#"{"value": 12, "from": "mi", "to": "km"}"#;
        let got = r
            .route_with(q, None, answering(&[("convert", q, a)]).as_mut(), &mut echo)
            .unwrap();
        assert!(got.is_hit());
        assert_eq!(tier(&got), Tier::Lexical);
        let q2 = "convert 40 mi to km";
        let a2 = r#"{"value": 40, "from": "mi", "to": "km"}"#;
        let got = r
            .route_with(
                q2,
                None,
                answering(&[("convert", q2, a2)]).as_mut(),
                &mut echo,
            )
            .unwrap();
        assert_eq!(tier(&got), Tier::Shape);
        let Routed::Hit { params, .. } = got else {
            panic!()
        };
        assert_eq!(params["value"], 40);
        let old = router(RouterConfig {
            min_score: 0.5,
            tiers: false,
            ..RouterConfig::default()
        });
        let got = old
            .route(
                q,
                &mut BagOfWords,
                answering(&[("convert", q, a)]).as_mut(),
                &mut echo,
            )
            .unwrap();
        assert!(got.is_hit());
        assert_eq!(tier(&got), Tier::Embedding);
    }

    /// A router with no embedder whose words never decide: every query
    /// with a shared word is a close call.
    fn close_calls() -> CacheRouter {
        let mut r = CacheRouter::new(RouterConfig {
            lexical_min: f32::INFINITY,
            ..RouterConfig::default()
        });
        for e in entries() {
            r.add_unembedded(e).unwrap();
        }
        r
    }

    /// A close call is verified: each candidate extracted and solved; the
    /// one that answers is the hit, with no question asked.
    #[test]
    fn a_close_call_is_the_candidate_that_verifies() {
        let r = close_calls();
        let q = "convert 12 mi to km for participants";
        let a = r#"{"value": 12, "from": "mi", "to": "km"}"#;
        // Only the conversion has an answer; sample size's extraction runs
        // out of tokens.
        let mut lm = answering(&[("convert", q, a)]);
        let got = r.route_with(q, None, lm.as_mut(), &mut echo).unwrap();
        assert_eq!(tier(&got), Tier::Pick);
        let Routed::Hit {
            entry, attempts, ..
        } = got
        else {
            panic!("{got:?}")
        };
        assert_eq!(entry, "units.length");
        assert_eq!(attempts.len(), 2, "both candidates tried: {attempts:?}");
    }

    /// Extracted in a batch, a close call and an accept score come to what
    /// they do one by one: the same answer, attempts and reasons.
    #[test]
    fn a_batch_routes_as_one_by_one_does() {
        let q = "convert 12 mi to km for participants";
        let a = r#"{"from":"mi","to":"km","value":12}"#;
        let zero = [0.0; crate::accept::SIGNALS];
        let scored = AcceptModel {
            mean: zero,
            scale: [1.0; crate::accept::SIGNALS],
            weights: zero,
            bias: 1.0,
            threshold: 0.5,
            sure: 0.9,
        };
        let power = r#"{"d":0.5,"power":0.8}"#;
        let tables: [&[(&str, &str, &str)]; 3] = [
            &[("convert", q, a)],
            &[("convert", q, a), ("participants", q, power)],
            &[],
        ];
        for accept in [None, Some(scored)] {
            for table in tables {
                let route = |batch: bool| {
                    let mut r = close_calls();
                    r.config.accept = accept.clone();
                    r.config.batch = batch;
                    let mut lm = answering(table);
                    r.route_with(q, None, lm.as_mut(), &mut echo).unwrap()
                };
                assert_eq!(route(true), route(false));
            }
        }
    }

    /// When a clear leader by words fails, a runner-up answers only if it
    /// takes all the query's numbers.
    #[test]
    fn a_fallback_takes_all_the_numbers() {
        let hit = |q: &str| {
            let mut r = CacheRouter::new(RouterConfig {
                lexical_min: 0.0,
                lexical_margin: 0.0,
                extract_options: json!({"max_tokens": 48}),
                ..RouterConfig::default()
            });
            for e in entries() {
                r.add_unembedded(e).unwrap();
            }
            let mut lm = answering(&[("participants", q, r#"{"d": 0.4, "power": 0.9}"#)]);
            let got = r.route_with(q, None, lm.as_mut(), &mut echo).unwrap();
            assert_eq!(tier(&got), Tier::Lexical);
            matches!(got, Routed::Hit { .. })
        };
        assert!(hit("convert to mi 0.4 and 0.9 participants km"));
        assert!(!hit("convert 5 to mi 0.4 and 0.9 participants km"));
    }

    /// A schema's choices find its entry when none of its texts do.
    #[test]
    fn an_entry_is_found_by_its_choices() {
        for on in [false, true] {
            let mut r = CacheRouter::new(RouterConfig {
                lexical_choices: on,
                ..RouterConfig::default()
            });
            let mut e = entries().remove(0);
            e.params["properties"]["from"]["enum"] = serde_json::json!(["km", "mi", "cm"]);
            r.add_unembedded(e).unwrap();
            let s = r.lexical.scores("250 cm");
            let found = s.iter().any(|x| x.1 > 0.0);
            // The number alone matches the example's; the unit adds to it.
            let plain = r.lexical.scores("250");
            let more = s[0].1 > plain.first().map_or(0.0, |x| x.1);
            assert!(found && more == on, "lexical_choices {on}: {s:?}");
        }
    }

    #[test]
    fn a_confirmed_wording_finds_its_entry() {
        let mut r = CacheRouter::new(RouterConfig::default());
        for e in entries() {
            r.add_unembedded(e).unwrap();
        }
        let p = json!({"value": 9, "from": "km", "to": "mi"});
        let q = "swap 9 km over into mi";
        let before = r.lexical.scores("swap 3 km over into mi")[0].1;
        assert_eq!(
            r.learn("units.length", q, &p, None).unwrap(),
            Learned::Added
        );
        assert!(r.lexical.scores("swap 3 km over into mi")[0].1 > before);
        // The same shape again; for another entry; parameters not its own.
        let again = r.learn("units.length", "swap 4 km over into mi", &p, None);
        assert_eq!(again.unwrap(), Learned::Known);
        let d = json!({"d": 0.4, "power": 0.9});
        let other = r.learn("stats.sample_size", "swap 5 km over into mi", &d, None);
        assert_eq!(other.unwrap(), Learned::Conflict("units.length".into()));
        let bad = r
            .learn("units.length", "turn 5 km around", &d, None)
            .unwrap();
        assert!(matches!(bad, Learned::Refused(_)), "{bad:?}");
        assert!(r.learn("gone", q, &p, None).is_err());
        assert_eq!(r.entry("units.length").unwrap().wordings, [q]);
    }

    /// With one accept score, every tier's candidate needs it: the same
    /// answer is a hit or a rejection by the threshold alone.
    #[test]
    fn one_score_accepts_or_rejects() {
        let q = "convert 12 mi to km";
        let a = r#"{"value": 12, "from": "mi", "to": "km"}"#;
        let zero = [0.0; crate::accept::SIGNALS];
        for (bias, hit) in [(2.0, true), (-2.0, false)] {
            let mut r = CacheRouter::new(RouterConfig {
                accept: Some(AcceptModel {
                    mean: zero,
                    scale: [1.0; crate::accept::SIGNALS],
                    weights: zero,
                    bias,
                    threshold: 0.5,
                    sure: 0.6,
                }),
                ..RouterConfig::default()
            });
            for e in entries() {
                r.add_unembedded(e).unwrap();
            }
            let mut lm = answering(&[("convert", q, a)]);
            for pass in 0..2 {
                let got = r.route_with(q, None, lm.as_mut(), &mut echo).unwrap();
                assert_eq!(matches!(got, Routed::Hit { .. }), hit, "{got:?}");
                let want = match (hit, pass) {
                    (false, _) => Tier::Rejected,
                    (true, 0) => Tier::Pick,
                    _ => Tier::Shape,
                };
                assert_eq!(tier(&got), want);
            }
        }
    }

    /// The extractor may refuse unless told not to, or the options say.
    #[test]
    fn extraction_may_abstain_by_default() {
        let asked = |config| CacheRouter::new(config).extract_options()["abstain"].clone();
        let d = RouterConfig::default;
        assert_eq!(asked(d()), json!(true));
        let off = RouterConfig {
            abstain: false,
            ..d()
        };
        assert_eq!(asked(off), json!(false));
        let said = RouterConfig {
            extract_options: json!({"abstain": false}),
            ..d()
        };
        assert_eq!(asked(said), json!(false));
    }

    /// No candidate verifies: rejected, each one's reason kept.
    #[test]
    fn a_close_call_none_verifies_is_rejected() {
        let r = close_calls();
        let mut lm = answering(&[]);
        let got = r
            .route_with(
                "convert 9 participants to power",
                None,
                lm.as_mut(),
                &mut echo,
            )
            .unwrap();
        assert_eq!(tier(&got), Tier::Rejected);
        let Routed::Miss { attempts, .. } = got else {
            panic!("{got:?}")
        };
        assert_eq!(attempts.len(), 2);
        assert!(attempts.iter().all(|a| a.miss.is_some()));
    }

    /// Several verify: an answer taking nothing from the query is dropped;
    /// of the grounded, the one using more of its numbers wins; an exact
    /// tie goes, with `pick_ask`, to the extractor by letter.
    #[test]
    fn verified_answers_are_ranked_by_what_they_take_from_the_query() {
        let r = close_calls();
        let q = "convert 12 mi to km for participants";
        let a = r#"{"value": 12, "from": "mi", "to": "km"}"#;
        // Sample size answers too, with numbers the query does not have.
        let mut lm = answering(&[
            ("convert", q, a),
            ("participants", q, r#"{"d": 0.5, "power": 0.8}"#),
        ]);
        let Routed::Hit {
            entry, attempts, ..
        } = r.route_with(q, None, lm.as_mut(), &mut echo).unwrap()
        else {
            panic!()
        };
        assert_eq!(entry, "units.length");
        assert!(
            attempts
                .iter()
                .any(|a| a.miss.as_deref() == Some("its parameters take nothing from the query"))
        );
        // Both grounded; sample size uses both numbers, conversion one.
        let q = "convert 0.5 mi to km for participants at power 0.8";
        let a = r#"{"value": 0.5, "from": "mi", "to": "km"}"#;
        let mut lm = answering(&[
            ("convert", q, a),
            ("participants", q, r#"{"d": 0.5, "power": 0.8}"#),
        ]);
        let Routed::Hit { entry, .. } = r.route_with(q, None, lm.as_mut(), &mut echo).unwrap()
        else {
            panic!()
        };
        assert_eq!(entry, "stats.sample_size");
        // A tie (one number each), asked: the extractor says B.
        let mut asking = close_calls();
        asking.config.pick_ask = true;
        let mut lm = answering(&[
            ("convert", q, a),
            ("participants", q, r#"{"d": 0.5, "power": 0.9}"#),
            ("", q, r#"{"entry": "B"}"#),
        ]);
        let Routed::Hit {
            entry, attempts, ..
        } = asking.route_with(q, None, lm.as_mut(), &mut echo).unwrap()
        else {
            panic!()
        };
        // Lettered in the candidates' order: B is the second tried.
        assert_eq!(entry, attempts[1].entry);
    }

    /// Only a sure tier's hit is remembered by shape: a verified close call
    /// is decided again for the next query of its shape.
    #[test]
    fn a_close_calls_hit_is_not_remembered_by_shape() {
        let r = close_calls();
        for v in [12, 40] {
            let q = format!("convert {v} mi to km for participants");
            let a = format!(r#"{{"value": {v}, "from": "mi", "to": "km"}}"#);
            let mut lm = answering(&[("convert", &q, &a)]);
            let got = r.route_with(&q, None, lm.as_mut(), &mut echo).unwrap();
            assert_eq!(tier(&got), Tier::Pick, "{v}");
        }
    }

    /// A remembered shape whose entry no longer answers is forgotten and
    /// the query ranked afresh.
    #[test]
    fn a_shape_that_fails_is_forgotten() {
        let r = router(RouterConfig {
            min_score: 0.5,
            ..RouterConfig::default()
        });
        let q = "convert 12 mi to km";
        let a = r#"{"value": 12, "from": "mi", "to": "km"}"#;
        let got = r
            .route_with(q, None, answering(&[("convert", q, a)]).as_mut(), &mut echo)
            .unwrap();
        assert_eq!(tier(&got), Tier::Lexical);
        // The same shape; the program refuses it now.
        let q2 = "convert 40 mi to km";
        let mut no = |_: &Entry, _: &Value| -> Result<Value> { Err(anyhow!("no")) };
        let got = r
            .route_with(
                q2,
                None,
                answering(&[("convert", q2, r#"{"value": 40, "from": "mi", "to": "km"}"#)])
                    .as_mut(),
                &mut no,
            )
            .unwrap();
        let Routed::Miss {
            attempts, tier: t, ..
        } = got
        else {
            panic!("{got:?}")
        };
        assert_eq!(t, Tier::Lexical, "ranked afresh after the shape failed");
        assert!(
            attempts.len() >= 2,
            "the shape's try, then the ranking's: {attempts:?}"
        );
        assert!(r.shapes_mut().is_empty(), "the failed shape is forgotten");
    }

    #[test]
    fn entries_are_added_once_and_checked() {
        let mut r = router(RouterConfig::default());
        let dup = entries().remove(0);
        assert!(r.add(dup, &mut BagOfWords).is_err());
        let mut bad = entries().remove(1);
        bad.id = "bad".into();
        bad.template = "participants for {effect}".into();
        assert!(r.add(bad, &mut BagOfWords).is_err());
        assert_eq!(r.entries().len(), 2);
        assert!(r.entry("stats.sample_size").is_some());
        // An empty cache misses everything.
        let empty = CacheRouter::new(RouterConfig::default());
        let mut lm = answering(&[]);
        let got = empty
            .route("anything", &mut BagOfWords, lm.as_mut(), &mut echo)
            .unwrap();
        assert!(!got.is_hit());
    }

    #[test]
    fn parts_round_trip_without_embedding_again() {
        let config = RouterConfig {
            min_score: 0.5,
            ..RouterConfig::default()
        };
        let r = router(config.clone());
        let (entries, index) = r.to_parts();
        let back = CacheRouter::from_parts(entries.clone(), &index, config.clone()).unwrap();
        let q = "convert 7 km to m";
        let a = r#"{"value": 7, "from": "km", "to": "m"}"#;
        let first = r
            .route(
                q,
                &mut BagOfWords,
                answering(&[("convert", q, a)]).as_mut(),
                &mut echo,
            )
            .unwrap();
        let again = back
            .route(
                q,
                &mut BagOfWords,
                answering(&[("convert", q, a)]).as_mut(),
                &mut echo,
            )
            .unwrap();
        assert!(first.is_hit());
        assert_eq!(first, again);
        // Entries and index must agree.
        assert!(CacheRouter::from_parts(entries[..1].to_vec(), &index, config.clone()).is_err());
        assert!(CacheRouter::from_parts(entries, &[], config).is_err());
    }
}
