import json

import numpy as np
import pandas as pd
import pytest

from upnext.baselines import MarkovNext, Popularity, SessionCooc
from upnext.evaluate import bootstrap_ci, fresh_sessions, sample_sessions, session_scores
from upnext.extract import extract, parse_listen
from upnext.sessions import build_sessions, load_sessions
from upnext.synth import make_listens


def test_parse_listen_prefers_server_mapping():
    line = json.dumps({
        "user_name": "rob", "listened_at": 100,
        "track_metadata": {"track_name": "T", "artist_name": "A",
                           "additional_info": {"recording_mbid": "client"},
                           "mbid_mapping": {"recording_mbid": "server"}},
    }).encode()
    assert parse_listen(line)["recording_mbid"] == "server"


def test_parse_listen_handles_missing_and_garbage():
    assert parse_listen(b"not json") is None
    assert parse_listen(b'{"user_name": "x"}') is None
    row = parse_listen(b'{"user_id": 7, "listened_at": 5, "track_metadata": {"track_name": "T"}}')
    assert row["user"] == "7" and row["recording_mbid"] is None


def test_parse_listen_reads_dump_style_record():
    # Real dump files use `timestamp` and carry a top-level recording_msid.
    line = json.dumps({"user_id": 1, "user_name": "u", "timestamp": 1764374400, "recording_msid": "m",
                       "track_metadata": {"track_name": "T", "artist_name": "A",
                                          "additional_info": {"recording_mbid": "r"}}}).encode()
    row = parse_listen(line)
    assert row["ts"] == 1764374400 and row["recording_mbid"] == "r" and row["recording_msid"] == "m"


def _write(tmp_path, listens):
    raw = tmp_path / "raw"
    raw.mkdir()
    with open(raw / "0.listens", "w") as fh:
        for user, ts, mbid in listens:
            fh.write(json.dumps({"user_name": user, "listened_at": ts,
                                 "track_metadata": {"mbid_mapping": {"recording_mbid": mbid}}}) + "\n")
    out = tmp_path / "listens"
    extract(raw, out)
    return out


def test_sessions_cut_at_gap_and_split_by_time(tmp_path):
    minute = 60
    listens = [
        # user a: one session of 3, then (2h gap) one session of 2
        ("a", 0, "x"), ("a", 3 * minute, "y"), ("a", 6 * minute, "z"),
        ("a", 130 * minute, "x"), ("a", 133 * minute, "y"),
        # user b: a late session that must land in test
        ("b", 1000 * minute, "y"), ("b", 1003 * minute, "x"),
        # a lone listen: session of length 1 is dropped
        ("c", 5 * minute, "x"),
    ]
    out = tmp_path / "sessions"
    stats = build_sessions(_write(tmp_path, listens), out, min_plays=1, split_ts=500 * minute)
    assert stats["train"]["sessions"] == 2 and stats["test"]["sessions"] == 1
    train = load_sessions(out / "train.parquet")
    assert sorted(len(s) for s in train) == [2, 3]
    vocab = pd.read_parquet(out / "vocab.parquet").set_index("idx")["item"]
    assert [vocab[i] for i in load_sessions(out / "test.parquet")[0]] == ["y", "x"]


def test_extract_time_window(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with open(raw / "0.listens", "w") as fh:
        for ts in (10, 20, 30):
            fh.write(json.dumps({"user_name": "u", "listened_at": ts, "track_metadata": {}}) + "\n")
    stats = extract(raw, tmp_path / "out", since=15, until=30)
    assert stats["kept"] == 1 and stats["out_of_window"] == 2 and stats["kept_without_mbid"] == 1


def test_extract_parquet_archive(tmp_path):
    import tarfile

    import pyarrow as pa
    import pyarrow.parquet as pq

    from upnext.extract_parquet import extract_all

    src = tmp_path / "src"
    src.mkdir()
    table = pa.table({
        "listened_at": pa.array([1_000_000_000, 1_700_000_000, 1_700_000_300], pa.timestamp("s")).cast(pa.timestamp("ns")),
        "user_id": pa.array([7, 7, 8], pa.int64()),
        "recording_msid": ["m1", "m2", "m3"],
        "artist_name": ["A", "B", "C"],
        "recording_name": ["x", "y", "z"],
        "recording_mbid": ["r1", "r2", None],
    })
    pq.write_table(table, src / "0.parquet")
    with tarfile.open(src / "listenbrainz-spark-dump-1.tar", "w") as tar:
        tar.add(src / "0.parquet", arcname="dump/0.parquet")
    total = extract_all(src, tmp_path / "out", since=1_600_000_000)
    assert total["rows_in"] == 3 and total["kept"] == 2 and total["kept_without_mbid"] == 1
    out = pd.read_parquet(tmp_path / "out" / "listenbrainz-spark-dump-1.parquet")
    assert out["user"].tolist() == ["7", "8"] and out["ts"].tolist() == [1_700_000_000, 1_700_000_300]
    assert out["track"].tolist() == ["y", "z"]

    # A second archive added later: the re-run keeps the first archive's counts.
    with tarfile.open(src / "listenbrainz-spark-dump-2.tar", "w") as tar:
        tar.add(src / "0.parquet", arcname="dump/0.parquet")
    total = extract_all(src, tmp_path / "out", since=1_600_000_000)
    assert total["rows_in"] == 6 and total["kept"] == 4 and len(total["archives"]) == 2
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_metrics_on_a_hand_checked_case():
    class Fixed:
        def recommend(self, prefix, k):
            return np.array([9, 5, 7])[:k]

    # questions: predict 5 (rank 2), predict 7 (rank 3), predict 1 (miss)
    scores = session_scores(Fixed(), [np.array([0, 5, 7, 1])], k=3)
    assert scores["hit@3"][0] == pytest.approx(2 / 3)
    assert scores["mrr@3"][0] == pytest.approx((1 / 2 + 1 / 3) / 3)


def test_bootstrap_ci_brackets_the_mean():
    ci = bootstrap_ci(np.random.default_rng(0).random(500))
    assert ci["lo"] < ci["mean"] < ci["hi"] and ci["hi"] - ci["lo"] < 0.1


def test_baseline_ordering_on_synthetic_data(tmp_path):
    """Order matters in the synthetic data, so markov > cooc > popularity must hold."""
    raw = tmp_path / "raw"
    make_listens(raw, users=150, albums=60, days=40)
    extract(raw, tmp_path / "listens")
    build_sessions(tmp_path / "listens", tmp_path / "sessions", min_plays=3, test_days=8)
    train = load_sessions(tmp_path / "sessions" / "train.parquet")
    test = load_sessions(tmp_path / "sessions" / "test.parquet")
    assert len(train) > 200 and len(test) > 50
    hit = {}
    for name, model in [("pop", Popularity()), ("cooc", SessionCooc()), ("markov", MarkovNext())]:
        hit[name] = session_scores(model.fit(train), test, k=5)["hit@5"].mean()
    assert hit["markov"] > hit["cooc"] > hit["pop"]


def test_gru_recommender_learns_and_matches_itself(tmp_path):
    torch = pytest.importorskip("torch")
    from upnext.gru import GRURecommender

    raw = tmp_path / "raw"
    make_listens(raw, users=120, albums=30, days=40)
    extract(raw, tmp_path / "listens")
    build_sessions(tmp_path / "listens", tmp_path / "sessions", min_plays=3, test_days=8)
    train = load_sessions(tmp_path / "sessions" / "train.parquet")
    test = load_sessions(tmp_path / "sessions" / "test.parquet")[:300]

    gru = GRURecommender(emb_dim=32, hidden=64, lr=5e-3, batch_size=64, max_epochs=6, device="cpu", log_every=0).fit(train)
    # recommend_all must agree with asking prefix by prefix
    sess = test[0]
    rows = gru.recommend_all(sess, 5)
    for t in range(1, len(sess)):
        assert rows[t - 1].tolist() == gru.recommend(sess[:t], 5).tolist()
    assert (rows >= 0).all()  # never recommends the padding slot
    # order carries signal in the synthetic data, so the GRU must clearly beat popularity
    # save / load round trip gives the same answers
    gru.save(tmp_path / "gru.pt")
    again = GRURecommender.load(tmp_path / "gru.pt")
    assert again.recommend_all(sess, 5).tolist() == rows.tolist()

    # blend: weight 0 is the GRU exactly; recommend_all agrees with recommend; probabilities are sane
    from upnext.blend import Blend, MarkovProbs, tune_weight

    probs = gru.probabilities_all(sess)
    assert probs.shape == (len(sess) - 1, gru.num_items_)
    assert torch.allclose(probs.sum(-1), torch.ones(len(sess) - 1), atol=1e-4)
    mk = MarkovProbs().fit(train)
    ids, p = mk.lookup(int(train[0][0]))
    assert ids.tolist() == sorted(ids.tolist()) and 0 < p.sum() <= 1.0 + 1e-5
    assert [r.tolist() for r in Blend(gru, mk, 0.0).recommend_all(sess, 5)] == rows.tolist()
    half = Blend(gru, mk, 0.5)
    both = half.recommend_all(sess, 5)
    for t in range(1, len(sess)):
        assert both[t - 1].tolist() == half.recommend(sess[:t], 5).tolist()
    by_weight = tune_weight(half, test[:50], k=5, grid=(0.0, 0.5))
    assert abs(by_weight[0.0] - session_scores(gru, test[:50], k=5)["hit@5"].mean()) < 1e-9

    hit_gru = session_scores(gru, test, k=5)["hit@5"].mean()
    hit_pop = session_scores(Popularity().fit(train), test, k=5)["hit@5"].mean()
    assert hit_gru > hit_pop + 0.2


def test_slices_on_a_hand_checked_case():
    from upnext.slices import slice_table, tag_questions

    # training: user u1 played 0 -> 1 -> 2 in one sitting
    train = pd.DataFrame({"session_id": [0, 0, 0], "user": ["u1"] * 3, "pos": [0, 1, 2], "item_idx": [0, 1, 2]})
    # two test sittings: u1 plays 0, 1, 0 and a new listener u2 plays 2, 1
    sittings = pd.DataFrame({"user": ["u1", "u2"], "items": [np.array([0, 1, 0]), np.array([2, 1])]})
    q = pd.DataFrame({"sitting": [0, 0, 1], "t": [0, 1, 0], "last": [0, 1, 2], "target": [1, 0, 1],
                      "gru": [1, 0, 0], "markov": [1, 0, 0], "blend": [1, 1, 0]})
    q = tag_questions(q, sittings, train, num_items=3)

    assert q["pair seen in training"].str.startswith("yes").tolist() == [True, False, False]   # only 0 -> 1 was seen
    assert q["answer already played this sitting"].str.startswith("yes").tolist() == [False, True, False]
    assert q["listener played the answer in training"].str.startswith("yes").tolist() == [True, True, False]
    assert q["listener's training sittings"].tolist() == ["1 to 9", "1 to 9", "none (new listener)"]

    by_label = {r["label"]: r for r in slice_table(q, "pair seen in training")}
    unseen = by_label["no: never seen in that order"]
    assert unseen["questions"] == 2 and unseen["sittings"] == 2
    assert unseen["blend"]["mean"] == 0.5 and unseen["markov"]["mean"] == 0.0     # sitting 0: 1 of 1, sitting 1: 0 of 1
    assert unseen["blend_minus_markov"]["mean"] == 0.5


def test_sasrec_learns_never_peeks_and_reloads(tmp_path):
    torch = pytest.importorskip("torch")
    from upnext.gru import GRURecommender
    from upnext.sasrec import SASRecRecommender

    raw = tmp_path / "raw"
    make_listens(raw, users=120, albums=30, days=40)
    extract(raw, tmp_path / "listens")
    build_sessions(tmp_path / "listens", tmp_path / "sessions", min_plays=3, test_days=8)
    train = load_sessions(tmp_path / "sessions" / "train.parquet")
    test = load_sessions(tmp_path / "sessions" / "test.parquet")[:300]

    model = SASRecRecommender(emb_dim=32, layers=1, heads=2, dropout=0.1, lr=5e-3, batch_size=64, max_epochs=6,
                              device="cpu", log_every=0).fit(train)
    sess = test[0]
    rows = model.recommend_all(sess, 5)
    assert (rows >= 0).all()  # never recommends the padding slot

    # no peeking: the scores for a prefix must not depend on what comes after it.
    # (Compared as probabilities, not top-5 lists: near-ties can swap order between
    # one long pass and a separate short pass.)
    probs = model.probabilities_all(sess)
    assert torch.allclose(probs.sum(-1), torch.ones(len(sess) - 1), atol=1e-4)
    for t in range(1, len(sess)):
        alone = model.probabilities_all(np.append(sess[:t], 0))[-1]
        assert torch.allclose(probs[t - 1], alone, atol=1e-5)
        assert set(rows[t - 1].tolist()) == set(model.recommend(sess[:t], 5).tolist())

    # save / load round trip, and a file of one kind refuses to load as the other
    model.save(tmp_path / "sasrec.pt")
    again = SASRecRecommender.load(tmp_path / "sasrec.pt")
    assert (again.layers, again.heads) == (1, 2)
    assert again.recommend_all(sess, 5).tolist() == rows.tolist()
    with pytest.raises(AssertionError):
        GRURecommender.load(tmp_path / "sasrec.pt")
    # load_model picks the right class from what the file says it holds
    from upnext.sasrec import load_model

    assert type(load_model(tmp_path / "sasrec.pt")) is SASRecRecommender

    hit = session_scores(model, test, k=5)["hit@5"].mean()
    hit_pop = session_scores(Popularity().fit(train), test, k=5)["hit@5"].mean()
    assert hit > hit_pop + 0.2


def test_training_seed_changes_the_run_but_not_the_validation_sittings(monkeypatch):
    """--seed must give a different model while holding out the same sittings, so runs stay comparable."""
    pytest.importorskip("torch")
    import upnext.gru as gru_module
    from upnext.gru import GRURecommender

    rng = np.random.default_rng(0)
    sessions = [rng.integers(0, 30, size=rng.integers(2, 8)) for _ in range(300)]
    held_out = []
    real = gru_module.holdout_indices

    def recording_holdout(*args, **kwargs):
        train_idx, val_idx = real(*args, **kwargs)
        held_out.append(val_idx)
        return train_idx, val_idx

    monkeypatch.setattr(gru_module, "holdout_indices", recording_holdout)

    runs = [GRURecommender(emb_dim=8, hidden=8, batch_size=32, max_epochs=1, device="cpu", log_every=0, seed=s).fit(sessions)
            for s in (0, 1)]
    assert held_out[0].tolist() == held_out[1].tolist()
    assert not np.allclose(runs[0].history_[0]["train_loss"], runs[1].history_[0]["train_loss"])


def test_fresh_sessions_are_exactly_the_ones_never_sampled():
    """The fresh check must score only sittings outside the reported sample, and all of them."""
    sessions = [np.array([i, i + 1]) for i in range(500)]
    used = sample_sessions(sessions, 120)
    fresh = fresh_sessions(sessions, used=120)
    used_ids = {int(s[0]) for s in used}
    fresh_ids = [int(s[0]) for s in fresh]
    assert len(fresh) == 380 and used_ids.isdisjoint(fresh_ids)
    assert used_ids | set(fresh_ids) == set(range(500))
    assert fresh_ids == sorted(fresh_ids)                  # file order, so the result does not depend on the sample
    assert fresh_sessions(sessions, used=500) == []


def test_fresh_rows_match_fresh_sessions():
    """The slice table and the fresh scorer must look at the same sittings, in the same order."""
    from upnext.slices import fresh_rows, sample_rows

    items = [np.array([i, i + 1, i + 2]) for i in range(300)]
    meta = pd.DataFrame({"user": [f"u{i % 7}" for i in range(300)], "items": items})
    assert [r[0] for r in fresh_rows(meta, 50)["items"]] == [int(s[0]) for s in fresh_sessions(items, used=50)]
    assert [r[0] for r in sample_rows(meta, 50)["items"]] == [int(s[0]) for s in sample_sessions(items, 50)]


def test_catalogue_names_each_song_by_its_usual_spelling(tmp_path):
    from upnext.catalogue import build

    rows = [  # (user, ts, recording, track, artist)
        ("a", 10, "x", "Song X", "Band"), ("b", 20, "x", "Song X", "Band"), ("c", 30, "x", "song x", "band"),
        ("a", 10, "x", "song x", "band"),  # the same play submitted twice: counts once
        ("a", 40, "y", None, None), ("b", 50, "y", "Song Y", "Solo"),  # a name beats no name
        ("c", 60, "z", "Zed", "Q"),
        ("a", 5, "x", "Too Early", "Band"),  # before --since: not counted
        ("a", 900, "x", "Test Period", "Band"),  # after the split: not counted
    ]
    listens = tmp_path / "listens"
    listens.mkdir()
    pd.DataFrame(rows, columns=["user", "ts", "recording_mbid", "track", "artist"]).assign(
        recording_msid="m").to_parquet(listens / "0.parquet")
    sessions = tmp_path / "sessions"
    build_sessions(listens, sessions, min_plays=1, split_ts=500, since=10)
    stats = build(listens, sessions, tmp_path / "catalogue.parquet", since=10)
    cat = pd.read_parquet(tmp_path / "catalogue.parquet").set_index("item")
    assert stats["recordings"] == 3 and stats["count_mismatch"] == 0
    assert tuple(cat.loc["x", ["track", "artist", "plays", "spellings"]]) == ("Song X", "Band", 3, 2)
    assert cat.loc["y", "track"] == "Song Y" and cat.loc["z", "artist"] == "Q"
    with pytest.raises(ValueError, match="time window"):  # the wrong --since no longer matches the counts
        build(listens, sessions, tmp_path / "other.parquet", since=None)


def test_serve_ranks_as_the_evaluation_code_and_names_the_songs(tmp_path):
    pytest.importorskip("torch")
    from upnext.blend import Blend, MarkovProbs
    from upnext.sasrec import SASRecRecommender
    from upnext.serve import MAX_HISTORY, Recommender

    raw = tmp_path / "raw"
    make_listens(raw, users=120, albums=30, days=40)
    extract(raw, tmp_path / "listens")
    build_sessions(tmp_path / "listens", tmp_path / "sessions", min_plays=3, test_days=8)
    train = load_sessions(tmp_path / "sessions" / "train.parquet")
    test = load_sessions(tmp_path / "sessions" / "test.parquet")[:40]
    model = SASRecRecommender(emb_dim=32, layers=1, heads=2, dropout=0.1, lr=5e-3, batch_size=64, max_epochs=2,
                              device="cpu", log_every=0).fit(train)
    vocab = pd.read_parquet(tmp_path / "sessions" / "vocab.parquet")
    catalogue = vocab.assign(track=[f"T{i}" for i in vocab["idx"]], artist="A")
    rec = Recommender(model, train, catalogue, weight=0.3)

    # same lists as the evaluation code, prefix by prefix (prefix passes, so compare as sets
    # for the model's own order, which near-ties can swap; see the transformer test above)
    blend, markov = Blend(model, MarkovProbs().fit(train), 0.3), MarkovNext().fit(train)
    for s in test[:10]:
        for t in range(1, len(s)):
            assert rec.ranked(s[:t], 10, "markov").tolist() == markov.recommend(s[:t], 10).tolist()
            assert set(rec.ranked(s[:t], 10, "blend").tolist()) == set(blend.recommend(s[:t], 10).tolist())

    # recording ids in, named songs out; unknown ids are dropped and reported
    s = test[0]
    ids = [vocab["item"][i] for i in s[:3]]
    out = rec.recommend(ids + ["not-a-song"], k=5, system="blend")
    assert out["used"] == 3 and out["dropped"] == ["not-a-song"] and out["fallback"] is None
    assert [r["recording_id"] for r in out["results"]] == [vocab["item"][i] for i in rec.ranked(s[:3], 5)]
    assert out["results"][0]["track"].startswith("T") and out["last_song"]["recording_id"] == ids[-1]
    for r in out["results"]:  # seen_pair agrees with the training counts
        follows = any(a == s[2] and b == rec.index[r["recording_id"]]
                      for x in train for a, b in zip(x[:-1].tolist(), x[1:].tolist()))
        assert r["seen_pair"] == follows and (r["p_markov"] > 0) == follows

    # nothing known: popularity, said so; only the last MAX_HISTORY songs are used
    out = rec.recommend(["not-a-song"], k=3)
    assert out["fallback"].startswith("popularity") and len(out["results"]) == 3
    long = [vocab["item"][0]] * (MAX_HISTORY + 5)
    assert rec.recommend(long, k=3)["ignored_as_too_old"] == 5
    with pytest.raises(ValueError):
        rec.recommend(ids, system="gru")
    assert rec.search("t1")[0]["track"].lower().startswith("t1")


def test_api_endpoints(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from upnext.api import create_app
    from upnext.sasrec import SASRecRecommender
    from upnext.serve import Recommender

    raw = tmp_path / "raw"
    make_listens(raw, users=60, albums=20, days=30)
    extract(raw, tmp_path / "listens")
    build_sessions(tmp_path / "listens", tmp_path / "sessions", min_plays=3, test_days=6)
    train = load_sessions(tmp_path / "sessions" / "train.parquet")
    model = SASRecRecommender(emb_dim=16, layers=1, heads=2, batch_size=64, max_epochs=1, device="cpu",
                              log_every=0).fit(train)
    vocab = pd.read_parquet(tmp_path / "sessions" / "vocab.parquet")
    catalogue = vocab.assign(track=[f"Song {i}" for i in vocab["idx"]], artist=None)  # artist missing on purpose
    test = load_sessions(tmp_path / "sessions" / "test.parquet")
    rec = Recommender(model, train, catalogue, weight=0.3, test=test)
    client = TestClient(create_app(rec))

    health = client.get("/health").json()
    assert health["status"] == "ok" and health["blend_weight"] == 0.3 and health["songs"] == len(vocab)

    found = client.get("/songs", params={"q": "song 1", "limit": 3}).json()
    assert 1 <= len(found) <= 3 and found[0]["artist"] is None
    assert client.get("/songs", params={"q": ""}).status_code == 422

    history = [vocab["item"][i] for i in train[0][:3]]
    for system in ("blend", "markov", "transformer"):
        r = client.post("/recommend", json={"history": history + ["nope"], "k": 5, "system": system})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["used"] == 3 and body["dropped"] == ["nope"] and len(body["results"]) == 5
        assert [x["recording_id"] for x in body["results"]] == \
            vocab["item"].to_numpy()[rec.ranked([rec.index[h] for h in history], 5, system)].tolist()
    assert client.post("/recommend", json={"history": history, "system": "gru"}).status_code == 422
    assert client.post("/recommend", json={"history": history, "k": 0}).status_code == 422
    assert client.post("/recommend", json={"history": []}).json()["fallback"].startswith("popularity")

    assert "What plays next?" in client.get("/").text
    # replay: each step's rank is where the real next song sits in that system's top 20
    i = next(j for j, x in enumerate(test) if len(x) >= 3)
    d = client.get("/replay", params={"sitting": i}).json()
    s = test[i]
    assert d["sitting"] == i and len(d["steps"]) == len(s) - 1
    for t, step in enumerate(d["steps"], 1):
        assert step["answer"]["recording_id"] == vocab["item"][s[t]]
        assert step["answer_is_replay"] == (s[t] in s[:t])
        for system, got in step["systems"].items():
            top = rec.ranked(s[:t], 20, system).tolist()
            assert got["rank"] == (top.index(s[t]) + 1 if s[t] in top else None)
    assert sum(st["systems"]["blend"]["rank"] is not None for st in d["steps"]) == d["hits"]["blend"]
    assert client.get("/replay", params={"sitting": len(test)}).status_code == 422


def test_normalise_makes_spellings_of_one_song_meet():
    from upnext.names import key, normalise

    assert normalise("Café del Mar") == "cafe del mar"
    assert normalise("Señorita (feat. Someone)") == "senorita"
    assert normalise("Body to Body [ft. X]") == "body to body"
    assert normalise("Hello - Remastered 2011") == "hello remastered 2011"  # versions stay apart
    assert normalise("A$AP Rocky feat. Drake", artist=True) == "a ap rocky"
    assert normalise("해금") == "해금" and normalise("Группа крови") == "группа крови"
    assert key("SWIM", "BTS") == key("swim ", "bts") != key("SWIM", "Other")
    assert normalise(None) == ""


def test_names_index_every_song_and_find_known_ones_by_text(tmp_path):
    from upnext.catalogue import build as build_catalogue
    from upnext.names import build, key

    rows = [  # (user, ts, recording id or None, msid, track, artist)
        ("a", 10, "x", "m1", "Song X", "Band"), ("b", 20, "x", "m1", "Song X", "Band"),
        ("c", 30, "x", "m2", "song x (feat. Guest)", "band"),  # same key as "Song X" / "Band"
        ("a", 40, "y", "m3", "Song Y", "Band"), ("b", 50, "y", "m3", "Song Y", "Band"),
        ("c", 60, "r", "m4", "Rare", "Band"),  # heard once: not a known song
        ("d", 70, None, "m5", "SONG Y", "Band"),  # no recording id, but its key finds y
        ("d", 80, None, "m6", "Nothing", "Nobody"),  # no id, unknown artist
        ("a", 900, "x", "m1", "Late", "Band"),  # test period: not counted
    ]
    listens = tmp_path / "listens"
    listens.mkdir()
    pd.DataFrame(rows, columns=["user", "ts", "recording_mbid", "recording_msid", "track", "artist"]).to_parquet(
        listens / "0.parquet")
    sessions = tmp_path / "sessions"
    build_sessions(listens, sessions, min_plays=2, split_ts=500, since=10)
    build_catalogue(listens, sessions, tmp_path / "catalogue.parquet", since=10)
    stats = build(listens, sessions, tmp_path / "names", since=10)

    vocab = pd.read_parquet(sessions / "vocab.parquet").set_index("item")["idx"]
    rec = pd.read_parquet(tmp_path / "names" / "recordings.parquet").set_index("item")
    keys = pd.read_parquet(tmp_path / "names" / "keys.parquet").set_index("key")
    artists = pd.read_parquet(tmp_path / "names" / "artists.parquet")
    assert sorted(rec.index) == ["r", "x", "y"] and rec.loc["x", "plays"] == 3
    assert rec.loc["x", "idx"] == vocab["x"] and pd.isna(rec.loc["r", "idx"])
    assert stats["catalogue_disagreements"] == 0
    assert keys.loc[key("Song X (ft. Guest)", "BAND"), "idx"] == vocab["x"]
    assert keys.loc[key("Song Y", "Band"), "plays"] == 3  # two with an id, one without
    assert pd.isna(keys.loc[key("Rare", "Band"), "idx"])
    assert pd.isna(keys.loc[key("Nothing", "Nobody"), "idx"])
    assert artists[artists["artist_key"] == "band"].sort_values("rank")["idx"].tolist() == [vocab["x"], vocab["y"]]
    assert stats["key_finds_the_right_song"] == 1.0 and stats["plays_without_id_matched_to_known_song"] == 0.5
    assert stats["unknown_recordings_left_with_known_artist"] == 1  # "Rare" by Band


def test_resolver_rules_in_order(tmp_path):
    from upnext.names import build
    from upnext.resolve import Resolver

    rows = [  # (user, ts, recording id or None, msid, track, artist)
        ("a", 10, "x", "m1", "Song X", "Band"), ("b", 20, "x", "m1", "Song X", "Band"),
        ("c", 30, "x", "m1", "Song X", "Band"),
        ("a", 40, "y", "m2", "Song Y", "Band"), ("b", 50, "y", "m2", "Song Y", "Band"),
        ("c", 60, "x2", "m3", "Song X", "Band"),  # a second id for "Song X": unknown id, same name
        ("d", 70, "r", "m4", "Rare", "Band"),  # unknown id by a known artist
        ("d", 80, "z", "m5", "Lonely", "Nobody"),  # unknown id, unknown artist
    ]
    listens = tmp_path / "listens"
    listens.mkdir()
    pd.DataFrame(rows, columns=["user", "ts", "recording_mbid", "recording_msid", "track", "artist"]).to_parquet(
        listens / "0.parquet")
    sessions = tmp_path / "sessions"
    build_sessions(listens, sessions, min_plays=2, split_ts=500, since=10)
    build(listens, sessions, tmp_path / "names", since=10)
    vocab = pd.read_parquet(sessions / "vocab.parquet").set_index("item")["idx"]
    res = Resolver(tmp_path / "names")

    got = res.resolve(["y", "x2", "r", "z", "never-heard",
                       {"track": "song x (feat. Guest)", "artist": "BAND"},
                       {"track": "Brand New", "artist": "Band"},
                       {"track": "Brand New", "artist": "Stranger"},
                       {"recording_id": "never-heard", "track": "Song Y", "artist": "Band"},
                       {"recording_id": "y", "track": "Something Else", "artist": "Nobody"}])
    assert [(g["rule"], g["idx"]) for g in got] == [
        ("known", vocab["y"]), ("same name", vocab["x"]), ("artist", vocab["x"]), ("unknown", None),
        ("unknown", None), ("same name", vocab["x"]), ("artist", vocab["x"]), ("unknown", None),
        ("same name", vocab["y"]),  # an unheard id falls back to the text given with it
        ("known", vocab["y"]),  # a known id wins over its text
    ]
    assert got[2]["track"] == "Rare" and got[2]["artist_key"] == "band"
    assert res.resolve([]) == []
    assert [g["rule"] for g in res.resolve(["y", "r"])] == ["known", "artist"]  # ids only, no text at all
    table = res.rules_for_all_recordings().set_index("item")
    assert table.loc["x2", "rule"] == "same name" and table.loc["r", "rule"] == "artist"
    assert table.loc["z", "rule"] == "unknown" and table.loc["y", "idx"] == vocab["y"]


def test_context_keeps_unknown_songs_without_changing_the_questions(tmp_path):
    from upnext.context import build

    rows = [  # (user, ts, recording id, msid, track, artist); x and y are known, u1..u3 are not
        ("a", 0, "u1", "m1", "One", "Band"), ("a", 60, "x", "m2", "X", "Band"), ("a", 120, "u2", "m3", "Two", "Nobody"),
        ("a", 180, "y", "m4", "Y", "Band"), ("a", 240, "x", "m2", "X", "Band"), ("a", 240, "y", "m4", "Y", "Band"),
        ("a", 300, "u3", "m5", "Three", "Band"),  # after the last known song: nothing is asked after it
        ("b", 0, "x", "m2", "X", "Band"), ("b", 60, "y", "m4", "Y", "Band"),
        ("c", 9000, "x", "m2", "X", "Band"), ("c", 9060, "u3", "m5", "Three", "Band"), ("c", 9120, "y", "m4", "Y", "Band"),
    ]
    listens = tmp_path / "listens"
    listens.mkdir()
    pd.DataFrame(rows, columns=["user", "ts", "recording_mbid", "recording_msid", "track", "artist"]).to_parquet(
        listens / "0.parquet")
    sessions = tmp_path / "sessions"
    build_sessions(listens, sessions, min_plays=2, split_ts=5000)
    stats = build(listens, sessions, tmp_path / "context")
    assert stats["train_known_songs_differ"] == 0 and stats["test_known_songs_differ"] == 0
    assert stats["train"]["unknown_plays"] == 2 and stats["test"]["unknown_plays"] == 1

    ctx = pd.read_parquet(tmp_path / "context" / "train.parquet")
    a = ctx[ctx["session_id"] == ctx["session_id"].min()]
    assert a["item"].tolist()[:4] == ["u1", "x", "u2", "y"] and "u3" not in a["item"].tolist()
    ref = pd.read_parquet(sessions / "train.parquet")
    for sid, g in ctx.dropna(subset=["idx"]).groupby("session_id"):  # the known songs are the study's, in order
        assert g.sort_values("pos")["idx"].tolist() == ref[ref["session_id"] == sid].sort_values("pos")["item_idx"].tolist()


def test_standin_rules_build_the_history():
    from upnext.standin import resolved

    idx = np.array([-1, 0, -1, 1, -1])
    rule_of = ["artist", "known", "same name", "known", "unknown"]
    standin = np.array([5, -1, 7, -1, -1])
    assert resolved(idx, rule_of, standin, "drop")[0].tolist() == [0, 1]
    assert resolved(idx, rule_of, standin, "name")[0].tolist() == [0, 7, 1]
    songs, kind, which = resolved(idx, rule_of, standin, "artist")
    assert songs.tolist() == [5, 0, 7, 1] and kind.tolist() == [2, 0, 1, 0] and which.tolist() == [0, 1, 2, 3]


def test_transformer_reads_replaced_song_vectors_causally():
    torch = pytest.importorskip("torch")
    from upnext.sasrec import SASRecRecommender
    from upnext.standin import transformer_probs

    torch.manual_seed(0)
    rec = SASRecRecommender(16, 16, device="cpu", num_items=10, layers=1, heads=2)
    rec.num_items_ = 10
    rec.model_ = rec._build_model().eval()
    seq = np.array([3, 1, 4, 1, 5])
    plain = transformer_probs(rec, seq)
    assert torch.allclose(plain, rec.probabilities_all(np.append(seq, 0)))  # the study's own computation
    own = rec.model_.embedding.weight[torch.as_tensor(seq + 1)].detach().clone()
    mask = np.array([False, False, True, False, False])
    assert torch.allclose(transformer_probs(rec, seq, mask, own), plain)  # a song's own vector changes nothing
    other = own.clone()
    other[2] = torch.randn(16)
    swapped = transformer_probs(rec, seq, mask, other)
    assert torch.allclose(swapped[:2], plain[:2]) and not torch.allclose(swapped[2:], plain[2:])


def test_service_and_api_take_any_song_and_say_what_they_did(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from upnext.api import create_app
    from upnext.catalogue import build as build_catalogue
    from upnext.names import build as build_names
    from upnext.resolve import Resolver
    from upnext.sasrec import SASRecRecommender
    from upnext.serve import Recommender

    rows = [  # (user, ts, recording id, msid, track, artist): x and y known; x2 is x by name; r by Band; z unknown
        ("a", 10, "x", "m1", "Song X", "Band"), ("b", 20, "x", "m1", "Song X", "Band"), ("c", 30, "x", "m1", "Song X", "Band"),
        ("a", 40, "y", "m2", "Song Y", "Band"), ("b", 50, "y", "m2", "Song Y", "Band"),
        ("c", 60, "x2", "m3", "Song X", "Band"), ("d", 70, "r", "m4", "Rare", "Band"), ("d", 80, "z", "m5", "Lonely", "Nobody"),
    ]
    listens = tmp_path / "listens"
    listens.mkdir()
    pd.DataFrame(rows, columns=["user", "ts", "recording_mbid", "recording_msid", "track", "artist"]).to_parquet(
        listens / "0.parquet")
    sessions = tmp_path / "sessions"
    build_sessions(listens, sessions, min_plays=2, split_ts=500, since=10)
    build_catalogue(listens, sessions, tmp_path / "catalogue.parquet", since=10)
    build_names(listens, sessions, tmp_path / "names", since=10)
    vocab = pd.read_parquet(sessions / "vocab.parquet").set_index("item")["idx"]
    model = SASRecRecommender(16, 16, device="cpu", num_items=len(vocab), layers=1, heads=2)
    model.num_items_ = len(vocab)
    model.model_ = model._build_model().eval()
    train = [np.array([vocab["x"], vocab["y"]]), np.array([vocab["y"], vocab["x"]])]
    plain = Recommender(model, train, pd.read_parquet(tmp_path / "catalogue.parquet"), weight=0.3)
    rec = Recommender(model, train, pd.read_parquet(tmp_path / "catalogue.parquet"), weight=0.3,
                      resolver=Resolver(tmp_path / "names"))

    history = ["y", "x2", "r", "z", {"track": "song x (feat. Guest)", "artist": "BAND"}, {"track": "New", "artist": "Band"}]
    out = rec.recommend(history, k=2, system="blend")
    assert [r["rule"] for r in out["resolution"]] == ["known", "same name", "artist only", "unknown", "same name", "artist only"]
    assert [r["used"] for r in out["resolution"]] == [True, True, False, False, True, False]
    assert out["resolution"][1]["song"]["recording_id"] == "x" and out["resolution"][2]["heard_as"]["track"] == "Rare"
    assert out["used"] == 3 and out["dropped"] == ["r", "z", "New - Band"]
    used = [vocab["y"], vocab["x"], vocab["x"]]
    assert [r["recording_id"] for r in out["results"]] == [rec.catalogue["item"][i] for i in rec.ranked(used, 2)]
    # known ids rank exactly as without the name index
    assert rec.recommend(["y", "x"], k=2)["results"] == plain.recommend(["y", "x"], k=2)["results"]

    found = {s["recording_id"]: s["recommendable"] for s in rec.search("band", 10)}
    assert found == {"x": True, "y": True, "x2": False, "r": False}
    assert rec.search("100%") == [] and rec.search("_") == []  # wildcards are matched literally

    client = TestClient(create_app(rec))
    assert client.get("/health").json()["searchable_songs"] == 5
    assert {s["recording_id"] for s in client.get("/songs", params={"q": "lonely"}).json()} == {"z"}
    body = client.post("/recommend", json={"history": history, "k": 2}).json()
    assert [r["rule"] for r in body["resolution"]] == [r["rule"] for r in out["resolution"]]
    assert body["results"][0]["recording_id"] == out["results"][0]["recording_id"]
    assert client.post("/recommend", json={"history": [{"artist": "Band"}]}).status_code == 422

    # the demo sends three requests at once: the name index must answer from several threads
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda i: rec.recommend(history, k=2)["resolution"] if i % 2 else rec.search("band", 10),
                            range(200)))
    assert all(g == out["resolution"] for g in got[1::2]) and all(len(g) == 4 for g in got[0::2])


def test_open_task_scores_any_answer_and_reads_only_usable_songs():
    torch = pytest.importorskip("torch")
    from upnext.blend import MarkovProbs
    from upnext.open_task import KNOWN, ceilings, score_sitting, summarise
    from upnext.sasrec import SASRecRecommender
    from upnext.standin import transformer_probs

    torch.manual_seed(0)
    model = SASRecRecommender(16, 16, device="cpu", num_items=10, layers=1, heads=2)
    model.num_items_ = 10
    model.model_ = model._build_model().eval()
    train = [np.array([1, 3, 2]), np.array([3, 2, 4]), np.array([1, 2])]
    markov, probs = MarkovNext().fit(train), MarkovProbs().fit(train)
    to_known = np.full(KNOWN + 5, -1)
    to_known[:10] = np.arange(10)
    to_known[KNOWN + 1] = 3  # a song outside the 100,000 whose name matches known song 3
    s = np.array([KNOWN + 2, 1, KNOWN + 1, 2, KNOWN + 3])  # dropped, known, same name, known, outside
    rows = score_sitting(s, to_known, model, markov, probs, 0.3, markov.pop_.top_, k=5)

    assert [r["answer"] for r in rows] == [1, KNOWN + 1, 2, KNOWN + 3] and [r["used"] for r in rows] == [0, 1, 2, 3]
    pop = markov.pop_.top_[:5].tolist()  # no usable history yet: the most played songs
    assert rows[0]["markov_rr"] == rows[0]["blend_rr"] == (1 / (pop.index(1) + 1) if 1 in pop else 0.0)
    assert rows[1]["markov_rr"] == rows[3]["transformer_rr"] == 0.0  # answers outside the 100,000 are misses
    mk = markov.recommend(np.array([1, 3]), 5).tolist()  # the same-name match is read as song 3
    assert rows[2]["markov_rr"] == (1 / (mk.index(2) + 1) if 2 in mk else 0.0)
    tr = transformer_probs(model, np.array([1, 3]))[-1].topk(5).indices.tolist()
    assert rows[2]["transformer_rr"] == (1 / (tr.index(2) + 1) if 2 in tr else 0.0)

    summary = summarise([rows])
    assert summary["questions"] == 4 and summary["questions_with_no_usable_history"] == 1
    assert summary["by_answer"]["top_100k"]["questions"] == 2 and summary["by_answer"]["100k_to_425k"]["questions"] == 2
    assert ceilings([s]) == {"100k": 0.5, "425k": 1.0, "all": 1.0}


def test_saved_markov_table_ranks_exactly_as_markovnext(tmp_path):
    from upnext.markov_table import MarkovTable, build

    raw = tmp_path / "raw"
    make_listens(raw, users=80, albums=25, days=30)
    extract(raw, tmp_path / "listens")
    build_sessions(tmp_path / "listens", tmp_path / "sessions", min_plays=1, test_days=6)
    train = load_sessions(tmp_path / "sessions" / "train.parquet")
    test = load_sessions(tmp_path / "sessions" / "test.parquet")
    stats = build(tmp_path / "sessions", tmp_path / "markov")
    assert stats["transitions"] == sum(len(s) - 1 for s in train)
    for keep in (3, 200):  # a small keep cuts through ties, so their order is tested too
        ref, table = MarkovNext(keep=keep).fit(train), MarkovTable(tmp_path / "markov", keep=keep)
        assert table.top_[:50].tolist() == ref.pop_.top_[:50].tolist()
        for s in test[:200] + train[:200]:
            for t in range(1, len(s)):
                assert table.recommend(s[:t], 20).tolist() == ref.recommend(s[:t], 20).tolist()
    assert table.recommend(np.array([10**6]), 5).tolist() == ref.pop_.top_[:5].tolist()  # unseen song


def test_a_paused_and_resumed_run_ends_exactly_as_an_uninterrupted_one(tmp_path):
    torch = pytest.importorskip("torch")
    from upnext.sasrec import SASRecRecommender

    raw = tmp_path / "raw"
    make_listens(raw, users=60, albums=20, days=20)
    extract(raw, tmp_path / "listens")
    build_sessions(tmp_path / "listens", tmp_path / "sessions", min_plays=3, test_days=4)
    train = load_sessions(tmp_path / "sessions" / "train.parquet")
    settings = dict(emb_dim=16, layers=1, heads=2, dropout=0.1, lr=5e-3, batch_size=64, max_epochs=4, patience=5,
                    device="cpu", log_every=0, num_sampled=0, max_positions=300)

    whole = SASRecRecommender(**settings).fit(train)
    state = tmp_path / "state.pt"
    first = SASRecRecommender(**settings, resume=state, max_seconds=1e-6).fit(train)  # pauses after one epoch
    assert not first.finished_ and len(first.history_) == 1 and state.exists()
    second = SASRecRecommender(**settings, resume=state).fit(train)
    assert second.finished_ and len(second.history_) == len(whole.history_) == 4
    for a, b in zip(second.history_, whole.history_):
        assert a["val_hit@20"] == b["val_hit@20"] and a["train_loss"] == b["train_loss"]
    for k, v in whole.model_.state_dict().items():
        assert torch.equal(v, second.model_.state_dict()[k]), k
    again = SASRecRecommender(**settings, resume=state).fit(train)  # already finished: nothing more to train
    assert again.finished_ and len(again.history_) == 4


def test_open_hybrid_parts_are_the_blend_candidates(tmp_path):
    torch = pytest.importorskip("torch")
    from upnext.markov_table import MarkovTable, build
    from upnext.open_hybrid import sitting_parts, transformer_alone
    from upnext.sasrec import SASRecRecommender
    from upnext.standin import transformer_probs

    # open ids 0..11; the transformer knows 0..7; 9 is read as 2 (same name); 10 and 11 are dropped
    train = [np.array([0, 1, 2, 3]), np.array([1, 10, 2, 9]), np.array([3, 11, 4, 1]), np.array([5, 6, 7, 10])]
    rows = [(i, p, int(x)) for i, s in enumerate(train) for p, x in enumerate(s)]
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    pd.DataFrame(rows, columns=["session_id", "pos", "item_idx"]).to_parquet(sessions / "train.parquet")
    build(sessions, tmp_path / "markov")
    table = MarkovTable(tmp_path / "markov", keep=100)
    torch.manual_seed(0)
    model = SASRecRecommender(16, 16, device="cpu", num_items=8, layers=1, heads=2)
    model.num_items_ = 8
    model.model_ = model._build_model().eval()
    to_model = np.array([0, 1, 2, 3, 4, 5, 6, 7, -1, 2, -1, -1])

    s = np.array([10, 1, 9, 11, 2])
    parts = sitting_parts(model, s, to_model, table, top=5)
    assert [c for *_, c in parts] == [0, 1, 2, 2]  # usable songs before each question
    t_ids, t_p, f_ids, f_p, _ = parts[0]
    assert len(t_ids) == 0 and f_ids.tolist() == table.followers(10)[0].tolist() and not f_p.any()
    p = transformer_probs(model, np.array([1, 2]))[-1]  # question 3: history 1, 9->2 (11 is dropped)
    t_ids, t_p, f_ids, f_p, _ = parts[2]
    assert t_ids.tolist() == p.topk(5).indices.tolist() and np.allclose(t_p, p.topk(5).values.numpy())
    assert f_ids.tolist() == table.followers(9)[0].tolist()  # Markov reads the open id itself
    assert np.allclose(f_p, [float(p[i]) if i < 8 else 0.0 for i in f_ids])

    flat = {"sitting": np.zeros(4, np.int32), "answer": s[1:], "used": np.array([0, 1, 2, 2]),
            "top_ids": np.stack([np.pad(x[0], (0, 5 - len(x[0])), constant_values=-1) for x in parts])}
    r = transformer_alone(flat, table.top_, k=5)
    assert r["questions"] == 4 and r["questions_with_no_usable_history"] == 1


def test_hybrid_candidates_rank_as_a_direct_blend(tmp_path):
    torch = pytest.importorskip("torch")
    from upnext.baselines import _pad
    from upnext.markov_table import MarkovTable, build
    from upnext.open_hybrid import Candidates, all_parts
    from upnext.sasrec import SASRecRecommender

    rng = np.random.default_rng(0)
    train = [rng.integers(0, 30, rng.integers(2, 12)) for _ in range(200)]
    rows = [(i, p, int(x)) for i, s in enumerate(train) for p, x in enumerate(s)]
    (tmp_path / "s").mkdir()
    pd.DataFrame(rows, columns=["session_id", "pos", "item_idx"]).to_parquet(tmp_path / "s" / "train.parquet")
    build(tmp_path / "s", tmp_path / "m")
    table = MarkovTable(tmp_path / "m", keep=100)
    torch.manual_seed(0)
    model = SASRecRecommender(16, device="cpu", num_items=20, layers=1, heads=2)
    model.num_items_ = 20
    model.model_ = model._build_model().eval()
    to_model = np.where(np.arange(30) < 20, np.arange(30), -1)  # songs 20..29: Markov only
    sittings = [rng.integers(0, 30, rng.integers(2, 10)) for _ in range(40)]
    parts = all_parts(model, sittings, to_model, table, log_every=0)
    cands = Candidates(parts, sittings, table, k=5)
    f_start = np.concatenate([[0], np.cumsum(parts["f_count"])])
    last = np.concatenate([s[:-1] for s in sittings])
    for w in (0.0, 0.3, 0.9):
        rr = cands.rr(w)
        for q in range(len(rr)):
            keep = parts["top_ids"][q] >= 0
            t_ids, t_p = parts["top_ids"][q][keep].astype(np.int64), parts["top_p"][q][keep].astype(float)
            f, c = table.followers(int(last[q]))
            share = c / max(table.followed_[last[q]], 1)
            f_p = parts["f_p"][f_start[q]:f_start[q + 1]].astype(float)
            m = dict(zip(f.tolist(), share))
            extra = ~np.isin(f, t_ids)
            ids = np.concatenate([t_ids, f[extra]])
            score = w * np.concatenate([[m.get(int(b), 0.0) for b in t_ids], share[extra]]) \
                + (1 - w) * np.concatenate([t_p, f_p[extra]])
            top = _pad(ids[np.argsort(-score, kind="stable")[:5]], table.top_, 5)
            where = np.flatnonzero(top == parts["answer"][q])
            assert rr[q] == (1 / (where[0] + 1) if where.size else 0.0), (w, q)


def test_open_service_recommends_any_song_heard_in_training(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from upnext.api import create_app
    from upnext.markov_table import MarkovTable, build as build_markov
    from upnext.names import build as build_names
    from upnext.resolve import OpenResolver
    from upnext.sasrec import SASRecRecommender
    from upnext.serve_open import OpenRecommender

    rows = [  # x and y have 2+ plays (the transformer's songs); x2, r and z were heard once
        ("a", 10, "x", "m1", "Song X", "Band"), ("a", 40, "y", "m2", "Song Y", "Band"),
        ("b", 20, "x", "m1", "Song X", "Band"), ("b", 50, "y", "m2", "Song Y", "Band"),
        ("c", 30, "x", "m1", "Song X", "Band"), ("c", 60, "x2", "m3", "Song X", "Band"),
        ("d", 70, "r", "m4", "Rare", "Band"), ("d", 80, "z", "m5", "Lonely", "Nobody"),
    ]
    listens = tmp_path / "listens"
    listens.mkdir()
    pd.DataFrame(rows, columns=["user", "ts", "recording_mbid", "recording_msid", "track", "artist"]).to_parquet(
        listens / "0.parquet")
    build_sessions(listens, tmp_path / "known", min_plays=2, split_ts=500, since=10)
    build_sessions(listens, tmp_path / "open", min_plays=1, split_ts=500, since=10, vocab_size=10**6)
    build_names(listens, tmp_path / "known", tmp_path / "names", since=10)
    build_markov(tmp_path / "open", tmp_path / "markov")
    vocab = pd.read_parquet(tmp_path / "open" / "vocab.parquet").set_index("item")["idx"]
    assert vocab["x"] == 0 and vocab["y"] == 1  # the transformer's songs come first
    torch.manual_seed(0)
    model = SASRecRecommender(16, 16, device="cpu", num_items=2, layers=1, heads=2)
    model.num_items_ = 2
    model.model_ = model._build_model().eval()
    to_model = np.where(np.arange(len(vocab)) < 2, np.arange(len(vocab)), -1)
    rec = OpenRecommender(model, MarkovTable(tmp_path / "markov", keep=10**9), to_model,
                          OpenResolver(tmp_path / "names", tmp_path / "open" / "vocab.parquet"), weight=0.25)

    history = ["y", "x2", {"track": "Rare", "artist": "BAND"}, {"track": "New", "artist": "Band"}, "nope"]
    out = rec.recommend(history, k=3)
    assert [r["rule"] for r in out["resolution"]] == ["known", "known", "same name", "artist only", "unknown"]
    assert out["resolution"][2]["song"]["recording_id"] == "r" and out["used"] == 3
    assert out["dropped"] == ["New - Band", "nope"]
    # the last song is r: Markov says z next, a song the transformer cannot name (with only two songs,
    # the transformer's ~0.5 each outweighs Markov's 1.0 at weight 0.25, so z comes third)
    z = {r["recording_id"]: r for r in out["results"]}["z"]
    assert z["p_model"] == 0.0 and z["seen_pair"] is True and z["p_markov"] == 1.0
    assert rec.recommend(history, k=3, system="markov")["results"][0]["recording_id"] == "z"
    used = [vocab["y"], vocab["x2"], vocab["r"]]
    assert [r["recording_id"] for r in out["results"]] == [rec.describe([i])[0]["recording_id"] for i in rec.ranked(used, 3)]
    # no song the transformer knows: the blend is Markov alone, the transformer falls back on popularity
    alone = rec.recommend(["r"], k=3)
    assert alone["fallback"].startswith("markov") and rec.ranked([vocab["r"]], 3).tolist() == \
        rec.ranked([vocab["r"]], 3, "markov").tolist()
    assert rec.recommend(["r"], k=3, system="transformer")["fallback"].startswith("popularity")
    assert rec.recommend(["x2"], k=3)["fallback"].startswith("popularity")  # x2 ends its sitting: never followed
    # with history the transformer reads, the blend mixes both: x's followers y and x2, scored by both
    probs = rec._probs(np.array([vocab["x"]]))
    ids, p_t, p_m = rec._parts(np.array([vocab["x"]]), probs)
    assert set(ids.tolist()) == {0, 1, vocab["x2"]} and p_t[ids.tolist().index(vocab["x2"])] == 0.0
    assert np.isclose(p_m[ids.tolist().index(1)], 2 / 3)
    assert all(s["recommendable"] for s in rec.search("band", 10)) and len(rec.search("band", 10)) == 4

    client = TestClient(create_app(rec))
    health = client.get("/health").json()
    assert health["songs"] == health["searchable_songs"] == 5 and health["transformer_songs"] == 2
    body = client.post("/recommend", json={"history": history, "k": 3}).json()
    assert [r["recording_id"] for r in body["results"]] == [r["recording_id"] for r in out["results"]]

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda i: rec.recommend(history, k=3)["results"], range(100)))
    assert all(g == out["results"] for g in got)
