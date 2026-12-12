// Answers the demo page's API requests from files precomputed by scripts/make_static_demo.py,
// so the same demo.html runs with no server. Covers sittings of up to two songs (a starting song,
// then any song a system recommended after it) and a fixed set of test-sitting replays.
window.staticApi = (() => {
  const files = {};
  const load = (f) => files[f] || (files[f] = fetch(`data/${f}`).then((r) => {
    if (!r.ok) throw new Error(`missing data/${f}`);
    return r.json();
  }));
  const meta = load("meta.json");
  const TWO_DEEP = "This static copy covers two-song sittings: a starting song, then one of the songs recommended " +
    "after it (click one to add it). Remove a song to go back.";

  function response(file, key, history, system) {
    const a = file.after[key][system];
    const song = (id) => { const s = file.songs[id] || []; return {recording_id: id, track: s[0], artist: s[1], plays: s[2]}; };
    return {
      system, k: a.results.length, used: history.length, dropped: [], ignored_as_too_old: 0, fallback: a.fallback,
      resolution: history.map((id) => ({rule: "known", used: true, note: null, song: song(id)})),
      results: a.results.map(([id, pm, pt, seen], i) => ({rank: i + 1, ...song(id), recommendable: true,
                                                            p_markov: pm, p_model: pt, seen_pair: seen})),
    };
  }

  async function recommend({history, system}) {
    if (history.length === 0) return response((await meta).popular, "", history, system);
    if (history.length > 2) throw new Error(TWO_DEEP);
    let file;
    try { file = await load(`start/${history[0]}.json`); } catch (e) { throw new Error(TWO_DEEP); }
    const key = history.length === 1 ? "" : history[1];
    if (!(key in file.after)) throw new Error(TWO_DEEP);
    // songs named in this sitting's history must have names too: the first song is in meta's list
    const m = await meta;
    for (const s of m.starts) if (s[0] === history[0]) file.songs[s[0]] = file.songs[s[0]] || [s[1], s[2], s[3]];
    return response(file, key, history, system);
  }

  async function songs(q, limit) {
    q = q.trim().toLowerCase();
    if (!q) return [];
    return (await meta).starts.filter(([, track, artist]) => `${track} ${artist}`.toLowerCase().includes(q))
      .slice(0, limit).map(([id, track, artist, plays]) => ({recording_id: id, track, artist, plays, recommendable: true}));
  }

  async function replay(n) {
    const m = await meta;
    if (n === null) n = m.replays[Math.floor(Math.random() * m.replays.length)];
    if (!m.replays.includes(Number(n))) {
      throw new Error(`This static copy holds ${m.replays.length} of the ${m.of.toLocaleString()} test sittings; ` +
                      `use "Pick a random test sitting".`);
    }
    return load(`replay/${Number(n)}.json`);
  }

  // Say on the page what this copy covers.
  document.addEventListener("DOMContentLoaded", async () => {
    const m = await meta;
    const note = document.createElement("p");
    note.className = "note";
    note.innerHTML = `<b>Static copy:</b> answers are precomputed by the real systems for ${m.starts.length} starting songs, ` +
      `each followed by any song recommended after it, and for ${m.replays.length} test sittings. ` +
      `The live version, which takes any of the 2.1 million songs, runs from the project's code.`;
    document.querySelector(".tabs").before(note);
    document.getElementById("q").placeholder = `Search ${m.starts.length} starting songs by song or artist`;
    const footer = document.querySelector("footer");
    footer.innerHTML = footer.innerHTML.replace(/ API docs at .*$/s, "")
      .replace(/Search covers every recording heard\s+from/, "The systems learned from every recording heard from");
  });

  return async (path, body) => {
    const url = new URL(path, location.href);
    if (url.pathname.endsWith("/health")) return (await meta).health;
    if (url.pathname.endsWith("/songs")) return songs(url.searchParams.get("q") || "", Number(url.searchParams.get("limit") || 20));
    if (url.pathname.endsWith("/recommend")) return recommend(body);
    if (url.pathname.endsWith("/replay")) return replay(url.searchParams.get("sitting"));
    throw new Error(`no static answer for ${path}`);
  };
})();
