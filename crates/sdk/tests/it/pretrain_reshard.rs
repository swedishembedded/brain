// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for distributed pretraining that
// survives a change of cluster size without losing or repeating work for its
// clients. If your team needs expertise in elastic, exactly resumable training
// jobs then you can procure our services by sending an email to
// info@swedishembedded.com.

#![cfg(feature = "study")]

//! A resumable data-parallel pretraining run restarted at another world size through the SDK ([`brain::DataParallel::
//! reshard_from`]): two in-process ranks stop after three committed steps, three ranks continue them as a deliberate
//! reshard (no step applied again, every later step committed at three ranks, replicas bit-identical), and a restart
//! at the new size without a reshard, or naming a world that saved nothing, is refused by name.

use std::path::Path;

use brain::{DataParallel, FineTuneStatus, Pretrain, PretrainOutcome};

use crate::chat_fixture::TempDir;
use crate::from_scratch::{init, rank_state, write_corpus};

/// Every rank of `ranks` running `run` on its own thread, each outcome in rank order.
fn ranks(ranks: Vec<DataParallel>, run: &(dyn Fn(DataParallel) -> brain::Result<PretrainOutcome> + Sync)) -> Vec<brain::Result<PretrainOutcome>> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = ranks.into_iter().map(|rank| scope.spawn(move || run(rank))).collect();
        handles.into_iter().map(|h| h.join().expect("a rank's thread")).collect()
    })
}

#[brain_testutil::test]
fn a_pretraining_run_restarts_at_another_world_size_only_as_a_deliberate_reshard() {
    let dir = TempDir::new("pretrain-reshard");
    write_corpus(&dir.join("corpus.jsonl"), 200, 0);
    let made = init("qwen3", &dir.join("corpus.jsonl"), &dir.join("base"), 7).unwrap();
    let run = |out: String, state: &Path| Pretrain::from_pretrained(made.checkpoint.to_str().unwrap()).corpus(dir.join("corpus.jsonl")).steps(6).batch(2).block(32).lr(5e-3).seed(3).device(crate::chat_fixture::cpu()).out_dir(dir.join(out)).resume_state(state).checkpoint_every(1);
    let (two, three) = (dir.join("two.state"), dir.join("three.state"));
    // Two ranks of 2 rows of 32 tokens forward 128 tokens a step: a budget of 384 stops them after step 3, completed.
    let first = ranks(DataParallel::in_process(2).unwrap(), &|rank| run(format!("two{}", rank.rank()), &two).max_tokens(384).data_parallel(rank).run());
    for o in &first {
        assert_eq!(o.as_ref().map(|o| o.steps_completed).ok(), Some(3), "{:?}", o.as_ref().err());
    }

    let refused = ranks(DataParallel::in_process(3).unwrap(), &|rank| run(format!("plain{}", rank.rank()), &two).data_parallel(rank).run());
    assert!(refused.iter().all(|o| o.as_ref().is_err_and(|e| e.to_string().contains("another job, plan or world"))), "a state of two ranks is not resumed by three without a reshard: {:?}", refused.iter().map(|o| o.as_ref().err().map(ToString::to_string)).collect::<Vec<_>>());
    let wrong = ranks(DataParallel::in_process(3).unwrap().into_iter().map(|r| r.reshard_from(&two, 4, None).unwrap()).collect(), &|rank| run(format!("wrong{}", rank.rank()), &three).data_parallel(rank).run());
    assert!(wrong.iter().all(|o| o.as_ref().is_err_and(|e| e.to_string().contains("from 4 ranks"))), "a reshard naming a world that saved nothing: {:?}", wrong.iter().map(|o| o.as_ref().err().map(ToString::to_string)).collect::<Vec<_>>());
    std::fs::remove_dir_all(dir.join("three.state.job")).ok();

    let resharded: Vec<PretrainOutcome> = ranks(DataParallel::in_process(3).unwrap().into_iter().map(|r| r.reshard_from(&two, 2, None).unwrap()).collect(), &|rank| run(format!("three{}", rank.rank()), &three).data_parallel(rank).run()).into_iter().map(|o| o.expect("the resharded rank")).collect();
    for o in &resharded {
        assert_eq!((o.status, o.resumed_at, o.steps_completed, o.parallel.world_size), (FineTuneStatus::Completed, Some(3), 6, 3));
        assert_eq!((o.ledger.applied, o.ledger.attempted), (6, 6), "no step of the two-rank run is applied again");
    }
    assert!(resharded[0].checkpoint.is_some() && resharded[1..].iter().all(|o| o.checkpoint.is_none()), "rank 0 alone exports");
    let held = rank_state(&three, 0, 6);
    assert!((1..3).all(|r| rank_state(&three, r, 6) == held), "the three replicas are bit-identical");

    assert!(DataParallel::in_process(2).unwrap().remove(0).reshard_from(&two, 2, None).is_err(), "the same world is a resume");
    assert!(DataParallel::in_process(2).unwrap().remove(0).reshard_from(&two, 1, None).is_err(), "one process keeps no generations");
}
