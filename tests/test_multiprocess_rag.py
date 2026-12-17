"""Phase 4 multiprocessing regression tests for ChromaDB & registry synchronization (N6)."""

import multiprocessing
from pathlib import Path
import time

from config import Settings
from rag_pipeline import RAGManager
from tests.test_rag import DeterministicKeywordEmbeddings


def _mp_make_rag(persist_dir: str) -> RAGManager:
    settings = Settings(
        chroma_persist_dir=persist_dir,
        chroma_collection_name="mp_docs",
        chunk_size=180,
        chunk_overlap=20,
        rag_top_k=6,
        rag_min_relevance=0.05,
    )
    return RAGManager(settings=settings, embeddings=DeterministicKeywordEmbeddings())


def _worker_delete_after_signal(
    persist_dir: str,
    doc_id: str,
    reader_ready_ev,
    delete_done_ev,
) -> bool:
    rag = _mp_make_rag(persist_dir)
    assert reader_ready_ev.wait(timeout=20)
    ok = rag.delete_document(doc_id, owner_id="mp_owner")
    delete_done_ev.set()
    return ok


def _worker_reader_checks_stale_reload(
    persist_dir: str,
    target_doc_id: str,
    reader_ready_ev,
    delete_done_ev,
    result_q,
) -> None:
    rag = _mp_make_rag(persist_dir)
    # Warm up ChromaDB PersistentClient / HNSW cache before deletion in sibling process
    before = rag.retrieve("alpha warranty policy", owner_id="mp_owner")
    before_ids = {c.doc_id for c in before.chunks}
    reader_ready_ev.set()

    assert delete_done_ev.wait(timeout=20)
    after = rag.retrieve("alpha warranty policy", owner_id="mp_owner")
    after_ids = {c.doc_id for c in after.chunks}
    listed_ids = {d["doc_id"] for d in rag.list_documents(owner_id="mp_owner")}
    result_q.put((before_ids, after_ids, listed_ids))


def _worker_restart_setup(persist_dir: str, out_q) -> None:
    rag = _mp_make_rag(persist_dir)
    r1 = rag.ingest_bytes(b"Alpha policy document to delete before restart.", "alpha.txt", owner_id="mp_owner")
    r2 = rag.ingest_bytes(b"Beta LangGraph document to keep across restart.", "beta.txt", owner_id="mp_owner")
    assert r1.status == "ingested" and r2.status == "ingested"
    assert rag.delete_document(r1.doc_id, owner_id="mp_owner") is True
    out_q.put((r1.doc_id, r2.doc_id))


def _proc_ingest_wrapper(persist_dir: str, idx: int, start_ev, out_q) -> None:
    rag = _mp_make_rag(persist_dir)
    assert start_ev.wait(timeout=20)
    text = f"Multiprocess policy document number {idx} covering Python LangGraph ChromaDB."
    res = rag.ingest_bytes(text.encode("utf-8"), f"mp_doc_{idx}.txt", owner_id="mp_owner")
    out_q.put((idx, res.status, res.doc_id))


def test_n6_two_processes_ingest_simultaneously(tmp_path: Path):
    persist_dir = str(tmp_path / "mp_simultaneous_chroma")
    ctx = multiprocessing.get_context("spawn")
    start_ev = ctx.Event()
    out_q = ctx.Queue()

    p1 = ctx.Process(target=_proc_ingest_wrapper, args=(persist_dir, 1, start_ev, out_q))
    p2 = ctx.Process(target=_proc_ingest_wrapper, args=(persist_dir, 2, start_ev, out_q))
    p1.start()
    p2.start()
    time.sleep(0.3)
    start_ev.set()

    p1.join(timeout=30)
    p2.join(timeout=30)
    assert p1.exitcode == 0 and p2.exitcode == 0

    results = [out_q.get(timeout=5), out_q.get(timeout=5)]
    assert all(status == "ingested" for _, status, _ in results)

    rag = _mp_make_rag(persist_dir)
    docs = rag.list_documents(owner_id="mp_owner")
    assert len(docs) == 2
    expected_ids = {cid for d in docs for cid in d["chunk_ids"]}
    assert set(rag.vectorstore.get()["ids"]) == expected_ids


def test_n6_multiprocess_delete_invalidates_reader_cache(tmp_path: Path):
    persist_dir = str(tmp_path / "mp_del_read_chroma")
    seed_rag = _mp_make_rag(persist_dir)
    r_alpha = seed_rag.ingest_bytes(
        b"Alpha warranty policy allows 30 days return.",
        "alpha.txt",
        owner_id="mp_owner",
    )
    r_beta = seed_rag.ingest_bytes(
        b"Beta warranty policy allows 60 days exchange.",
        "beta.txt",
        owner_id="mp_owner",
    )
    assert r_alpha.status == "ingested" and r_beta.status == "ingested"
    # Release parent client handles before spawning sibling processes
    seed_rag._reset_vectorstore_client()

    ctx = multiprocessing.get_context("spawn")
    reader_ready_ev = ctx.Event()
    delete_done_ev = ctx.Event()
    result_q = ctx.Queue()

    p_reader = ctx.Process(
        target=_worker_reader_checks_stale_reload,
        args=(persist_dir, r_alpha.doc_id, reader_ready_ev, delete_done_ev, result_q),
    )
    p_deleter = ctx.Process(
        target=_worker_delete_after_signal,
        args=(persist_dir, r_alpha.doc_id, reader_ready_ev, delete_done_ev),
    )
    p_reader.start()
    p_deleter.start()
    p_reader.join(timeout=30)
    p_deleter.join(timeout=30)
    assert p_reader.exitcode == 0 and p_deleter.exitcode == 0

    before_ids, after_ids, listed_ids = result_q.get(timeout=5)
    assert r_alpha.doc_id in before_ids
    assert r_alpha.doc_id not in after_ids
    assert r_beta.doc_id in after_ids
    assert listed_ids == {r_beta.doc_id}


def test_n6_registry_consistency_after_process_restart(tmp_path: Path):
    persist_dir = str(tmp_path / "mp_restart_chroma")
    ctx = multiprocessing.get_context("spawn")
    out_q = ctx.Queue()

    p_setup = ctx.Process(target=_worker_restart_setup, args=(persist_dir, out_q))
    p_setup.start()
    p_setup.join(timeout=30)
    assert p_setup.exitcode == 0
    deleted_id, kept_id = out_q.get(timeout=5)

    # Fresh RAGManager in this process simulates restart
    restarted_rag = _mp_make_rag(persist_dir)
    docs = restarted_rag.list_documents(owner_id="mp_owner")
    assert [d["doc_id"] for d in docs] == [kept_id]
    stored_ids = set(restarted_rag.vectorstore.get()["ids"])
    assert stored_ids == set(docs[0]["chunk_ids"])
    assert all(not cid.startswith(deleted_id) for cid in stored_ids)

    out = restarted_rag.retrieve("Beta LangGraph document", owner_id="mp_owner")
    assert out.status == "sufficient"
    assert [c.doc_id for c in out.chunks] == [kept_id]


def _worker_four_upload_and_fail(persist_dir: str, idx: int, should_fail: bool, start_ev, out_q) -> None:
    rag = _mp_make_rag(persist_dir)
    assert start_ev.wait(timeout=20)
    if should_fail:
        orig_write = rag._write_manifest

        def _failing_write(manifest):
            raise OSError("Simulated concurrent manifest failure")

        rag._write_manifest = _failing_write
        res = rag.ingest_bytes(b"Failed concurrent doc content alpha.", "failed_upload.txt", owner_id="mp_owner")
        rag._write_manifest = orig_write
        out_q.put(("fail", idx, res.status, res.doc_id))
    else:
        text = f"Concurrent H3 upload document number {idx} discussing Python LangGraph."
        res = rag.ingest_bytes(text.encode("utf-8"), f"h3_doc_{idx}.txt", owner_id="mp_owner")
        out_q.put(("ok", idx, res.status, res.doc_id))


def test_h3_four_simultaneous_uploads_rollback_and_recovery(tmp_path: Path):
    persist_dir = str(tmp_path / "mp_h3_four_plus_fail")
    ctx = multiprocessing.get_context("spawn")
    start_ev = ctx.Event()
    out_q = ctx.Queue()

    procs = [
        ctx.Process(target=_worker_four_upload_and_fail, args=(persist_dir, i, False, start_ev, out_q))
        for i in range(4)
    ] + [
        ctx.Process(target=_worker_four_upload_and_fail, args=(persist_dir, 99, True, start_ev, out_q))
    ]
    for p in procs:
        p.start()
    time.sleep(0.3)
    start_ev.set()
    for p in procs:
        p.join(timeout=45)
        assert p.exitcode == 0

    results = [out_q.get(timeout=5) for _ in range(5)]
    ok_ids = {did for kind, _, status, did in results if kind == "ok" and status == "ingested"}
    assert len(ok_ids) == 4
    fail_statuses = [status for kind, _, status, _ in results if kind == "fail"]
    assert fail_statuses == ["error"]

    # Simulated process restart: registry matches ChromaDB chunk IDs cleanly
    rag_after = _mp_make_rag(persist_dir)
    docs = rag_after.list_documents(owner_id="mp_owner")
    assert {d["doc_id"] for d in docs} == ok_ids
    stored_ids = set(rag_after.vectorstore.get()["ids"])
    expected_ids = {cid for d in docs for cid in d["chunk_ids"]}
    assert stored_ids == expected_ids

    # Simulate restart recovery after manifest deletion
    rag_after.manifest_path.unlink()
    recovered = _mp_make_rag(persist_dir).reconcile_registry(owner_id="mp_owner")
    assert set(recovered["doc_ids"]) == ok_ids
