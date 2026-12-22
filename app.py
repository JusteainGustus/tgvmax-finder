"""TGV MAX Explorer — exploration des disponibilités TGV MAX (SNCF Open Data)."""
import hashlib
import heapq
import html
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

# =============================================================== 1. CONFIG
BASE = "https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets"
FIELDS = ("date,train_no,entity,axe,origine_iata,destination_iata,origine,"
          "destination,heure_depart,heure_arrivee,od_happy_card")
PAGE = 100
MAX_OFFSET = 10_000
PANEL_HEIGHT = 640          # hauteur commune de la liste (gauche) et de la carte (droite)
RETURN_DATES_SHOWN = 6      # nombre de dates affichées avant « Voir plus »
DISCLAIMER = ("Données issues de SNCF Open Data — dernière mise à jour selon la source "
              "(actualisation quotidienne, pas de temps réel). Disponibilités à vérifier "
              "sur SNCF Connect avant réservation. Le champ « od_happy_card » combine "
              "MAX JEUNE et MAX SENIOR : un trajet signalé n'est pas garanti en MAX JEUNE.")

# Tracé ferroviaire (jeu « Fichier de formes des lignes du Réseau Ferré National »).
RAIL_DATASET = "formes-des-lignes-du-rfn"
NODE_DECIMALS = 3           # sommets fusionnés à ~100 m : raccorde les lignes aux jonctions
SNAP_MAX_KM = 5.0           # distance max gare → voie la plus proche
ROUTE_COLOR = [61, 44, 141, 200]

# Coordonnées ajoutées à la main pour les libellés absents du référentiel des gares.
# Clé = nom normalisé (voir norm()). À compléter si des gares restent non localisées.
MANUAL_COORDS = {
    "PARIS INTRAMUROS": (48.8566, 2.3522),
}
ABBR = {"ST": "SAINT", "STE": "SAINTE"}
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]

st.set_page_config(page_title="TGV MAX Explorer", page_icon="🚄", layout="wide")


# =============================================================== 2. DONNÉES
def _get(url, params):
    r = requests.get(url, params=params, timeout=45)
    r.raise_for_status()
    return r.json()


def q(s):
    """Littéral texte ODSQL entre guillemets doubles (échappe \\ et \")."""
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def fetch_records(dataset, where, select):
    """Renvoie (lignes, tronqué).

    1) endpoint /exports/json : pas de limite de 10 000 résultats ;
    2) repli sur /records paginé (100 par page, offset < 10 000)."""
    params = {"select": select}
    if where:
        params["where"] = where
    try:
        data = _get(f"{BASE}/{dataset}/exports/json", params)
        if isinstance(data, list):
            return data, False
    except (requests.RequestException, ValueError):
        pass
    rows, offset = [], 0
    while offset < MAX_OFFSET:
        js = _get(f"{BASE}/{dataset}/records", {**params, "limit": PAGE, "offset": offset})
        res = js.get("results", []) if isinstance(js, dict) else []
        rows.extend(res)
        if len(res) < PAGE:
            return rows, False
        offset += PAGE
    return rows, True  # limite atteinte : résultats potentiellement incomplets


def to_dt(day, hm):
    try:
        h, m = (int(x) for x in str(hm).strip()[:5].split(":"))
        return datetime.fromisoformat(str(day)[:10]) + timedelta(hours=h, minutes=m)
    except (ValueError, TypeError):
        return pd.NaT


def prepare(df, day=None):
    """Nettoie et enrichit les lignes. `day` = date unique (ISO) ; si None,
    la colonne « date » de chaque ligne est utilisée (données multi-jours)."""
    df = df.dropna(subset=["origine", "destination", "heure_depart", "heure_arrivee"]).copy()
    days = df["date"] if day is None else [day] * len(df)
    df["dep"] = pd.to_datetime([to_dt(d, x) for d, x in zip(days, df["heure_depart"])])
    df["arr"] = pd.to_datetime([to_dt(d, x) for d, x in zip(days, df["heure_arrivee"])])
    df = df.dropna(subset=["dep", "arr"])
    over = df["arr"] < df["dep"]
    df.loc[over, "arr"] = df.loc[over, "arr"] + timedelta(days=1)
    df["overnight"] = df["arr"].dt.date > df["dep"].dt.date
    df["duree_min"] = ((df["arr"] - df["dep"]).dt.total_seconds() // 60).astype(int)
    # « Horaire nocturne » : départ avant minuit et arrivée le lendemain à 5 h ou plus tard.
    arr_min = df["arr"].dt.hour * 60 + df["arr"].dt.minute
    df["nocturne"] = df["overnight"] & (arr_min >= 5 * 60)
    df["train_no"] = df["train_no"].astype(str)
    for c in ("axe", "entity"):
        if c not in df:
            df[c] = None
    df = df.drop_duplicates(subset=["train_no", "origine", "destination", "dep"])
    return df.sort_values("dep").reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_day(day):
    where = f"date=date'{day}' AND od_happy_card='OUI'"
    rows, truncated = fetch_records("tgvmax", where, FIELDS)
    df = pd.DataFrame(rows)
    if df.empty:
        return df, truncated
    return prepare(df, day), truncated


@st.cache_data(ttl=1800, show_spinner=False)
def load_pair(origine, destination, since):
    """Trajets « OUI » origine → destination, de la date `since` (ISO) jusqu'à la
    fin de la fenêtre glissante de 30 jours du jeu de données."""
    where = (f"od_happy_card='OUI' AND origine={q(origine)} "
             f"AND destination={q(destination)} AND date>=date'{since}'")
    rows, _ = fetch_records("tgvmax", where, FIELDS)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return prepare(df)


# =============================================================== 3. TRAITEMENT
def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    return " ".join(ABBR.get(w, w) for w in s.split())


@st.cache_data(ttl=86400, show_spinner=False)
def load_geo():
    rows, _ = fetch_records("gares-de-voyageurs", None, "nom,position_geographique")
    idx = {}
    for r in rows:
        p = r.get("position_geographique") or {}
        if r.get("nom") and p.get("lat") is not None:
            idx.setdefault(norm(r["nom"]), []).append((float(p["lat"]), float(p["lon"])))
    return idx


def _unique(coords):
    """Une seule position, ou plusieurs très proches ; sinon ambigu → None."""
    lat0, lon0 = coords[0]
    if all(abs(a - lat0) < 0.05 and abs(b - lon0) < 0.05 for a, b in coords):
        return coords[0]
    return None


def resolve(name, idx):
    """(lat, lon, méthode) ou None. Pas de rapprochement flou : exact, manuel,
    puis préfixe uniquement s'il désigne UNE seule gare."""
    n = norm(name)
    if n in MANUAL_COORDS:
        return (*MANUAL_COORDS[n], "manuel")
    if n in idx and (c := _unique(idx[n])):
        return (*c, "exact")
    cands = [k for k in idx if k.startswith(n + " ") or n.startswith(k + " ")]
    if len(cands) == 1 and (c := _unique(idx[cands[0]])):
        return (*c, "préfixe")
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_all(names):
    try:
        idx = load_geo()
    except requests.RequestException:
        return {}, list(names)
    found, missing = {}, []
    for n in names:
        r = resolve(n, idx)
        if r:
            found[n] = r
        else:
            missing.append(n)
    return found, sorted(missing)


def find_itineraries(df, start, end, max_legs, min_wait, max_wait, max_total, cap=60_000):
    """Recherche en largeur. Correspondance uniquement dans une gare au libellé
    STRICTEMENT identique. Durée totale = arrivée finale − premier départ
    (attentes incluses). Limité aux trains de la date chargée."""
    by_origin = {o: list(g.itertuples(index=False)) for o, g in df.groupby("origine")}
    frontier = [(leg,) for leg in by_origin.get(start, [])]
    results = []
    for depth in range(1, max_legs + 1):
        nxt_frontier = []
        for path in frontier:
            last = path[-1]
            if (last.arr - path[0].dep) > max_total:
                continue
            if last.destination == end:
                results.append(path)
                continue
            if depth == max_legs:
                continue
            seen = {p.origine for p in path} | {last.destination}
            for nxt in by_origin.get(last.destination, []):
                wait = (nxt.dep - last.arr).total_seconds() / 60
                if min_wait <= wait <= max_wait and nxt.destination not in seen:
                    nxt_frontier.append(path + (nxt,))
        frontier = nxt_frontier[:cap]
    results.sort(key=lambda p: (p[-1].arr - p[0].dep, len(p), p[0].dep))
    return results


# ---------------------------------------------------------------- Réseau ferré
@dataclass
class RailGraph:
    uid: str
    lat: np.ndarray
    lon: np.ndarray
    latl: list
    lonl: list
    adj: list               # adj[i] = [(voisin, distance_km), ...]
    main_idx: np.ndarray    # sommets de la plus grande composante connexe
    background: list        # tracés allégés de tout le réseau (fond de carte optionnel)


def _km(lat1, lon1, lat2, lon2):
    k = 111.2
    return k * math.hypot(lat2 - lat1, (lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2)))


def _lines_of(shape):
    """Liste de polylignes [[lon, lat], ...] d'un champ geo_shape (Feature ou géométrie nue)."""
    if isinstance(shape, str):
        try:
            shape = json.loads(shape)
        except ValueError:
            return []
    if not isinstance(shape, dict):
        return []
    geom = shape.get("geometry") or shape
    coords, kind = geom.get("coordinates"), geom.get("type")
    if not coords:
        return []
    if kind == "LineString":
        return [coords]
    if kind == "MultiLineString":
        return list(coords)
    return []


def build_rail_graph(rows):
    """Graphe non orienté : sommet = cellule de ~100 m, arête = segment de voie."""
    pos, lat, lon, adj, edges, sections = {}, [], [], [], set(), []

    def node(x, y):
        k = (round(x, NODE_DECIMALS), round(y, NODE_DECIMALS))
        i = pos.get(k)
        if i is None:
            i = pos[k] = len(lat)
            lat.append(y)
            lon.append(x)
            adj.append([])
        return i

    for r in rows:
        for line in _lines_of(r.get("geo_shape")):
            prev, sec = None, []
            for pt in line:
                try:
                    i = node(float(pt[0]), float(pt[1]))
                except (TypeError, ValueError, IndexError):
                    continue
                if i == prev:
                    continue
                if prev is not None:
                    e = (prev, i) if prev < i else (i, prev)
                    if e not in edges:
                        edges.add(e)
                        w = _km(lat[prev], lon[prev], lat[i], lon[i])
                        adj[prev].append((i, w))
                        adj[i].append((prev, w))
                sec.append(i)
                prev = i
            if len(sec) > 1:
                sections.append(sec)

    # Plus grande composante connexe : évite d'accrocher une gare à un tronçon isolé.
    n = len(lat)
    comp, best, c = [-1] * n, (0, -1), 0
    for s in range(n):
        if comp[s] != -1:
            continue
        comp[s], size, stack = c, 0, [s]
        while stack:
            v = stack.pop()
            size += 1
            for u, _ in adj[v]:
                if comp[u] == -1:
                    comp[u] = c
                    stack.append(u)
        if size > best[0]:
            best = (size, c)
        c += 1
    main_idx = np.flatnonzero(np.array(comp) == best[1]) if n else np.array([], dtype=int)

    bg = []
    for sec in sections:
        keep = sec[::3]
        if keep[-1] != sec[-1]:
            keep.append(sec[-1])
        if len(keep) > 1:
            bg.append({"path": [[round(lon[i], 4), round(lat[i], 4)] for i in keep]})

    return RailGraph(uid=f"{n}-{len(edges)}", lat=np.array(lat), lon=np.array(lon),
                     latl=lat, lonl=lon, adj=adj, main_idx=main_idx, background=bg)


@st.cache_resource(ttl=86400, show_spinner=False)
def load_rail():
    """Graphe du réseau ferré exploité (None si indisponible)."""
    rows, _ = fetch_records(RAIL_DATASET, None, "geo_shape,mnemo")
    ops = [r for r in rows if str(r.get("mnemo") or "").upper().startswith("EXPLOIT")]
    g = build_rail_graph(ops or rows)
    return g if len(g.latl) else None


@st.cache_resource(show_spinner=False, max_entries=4096)
def snap(_g, uid, lat, lon):
    """Sommet du réseau le plus proche d'une gare (None si > SNAP_MAX_KM)."""
    idx = _g.main_idx
    if not len(idx):
        return None
    dy = (_g.lat[idx] - lat) * 111.2
    dx = (_g.lon[idx] - lon) * 111.2 * math.cos(math.radians(lat))
    d2 = dx * dx + dy * dy
    j = int(np.argmin(d2))
    return int(idx[j]) if math.sqrt(d2[j]) <= SNAP_MAX_KM else None


@st.cache_resource(show_spinner=False, max_entries=16)
def sssp(_g, uid, src):
    """Dijkstra depuis `src` : renvoie la liste des prédécesseurs (-1 = non atteint)."""
    n = len(_g.adj)
    dist = [math.inf] * n
    prev = [-1] * n
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, v = heapq.heappop(pq)
        if d > dist[v]:
            continue
        for u, w in _g.adj[v]:
            nd = d + w
            if nd < dist[u]:
                dist[u] = nd
                prev[u] = v
                heapq.heappush(pq, (nd, u))
    return prev


def build_chains(g, prev, src, dst_nodes):
    """Fusionne les plus courts chemins src → destinations en tracés sans doublon.
    Chaque tracé porte une épaisseur croissante avec le nombre de destinations desservies."""
    usage = {}
    for d in dst_nodes:
        v = d
        while v != src and v != -1:
            usage[v] = usage.get(v, 0) + 1
            v = prev[v]
    emitted, out = set(), []

    def flush(chain, u):
        if len(chain) > 1:
            out.append({"path": [[round(g.lonl[i], 4), round(g.latl[i], 4)] for i in chain],
                        "w": round(min(1.6 + 1.1 * math.log2(max(u, 1)), 6.0), 2)})

    for d in dst_nodes:
        v = d
        chain = [v]
        u = usage.get(v, 1)
        while v != src and v not in emitted:
            emitted.add(v)
            p = prev[v]
            chain.append(p)
            if p != src and usage.get(p, 0) != u:
                flush(chain, u)
                chain, u = [p], usage.get(p, 1)
            v = p
        flush(chain, u)
    return out


def route_paths(g, coords, pairs, anchors):
    """Tracés réels (paths) et couples non routables (straight, paires de noms)."""
    groups = {}
    for r in pairs.itertuples():
        if r.origine in coords and r.destination in coords:
            a, o = (r.origine, r.destination) if r.origine in anchors else (r.destination, r.origine)
            groups.setdefault(a, set()).add(o)
    paths, straight = [], set()
    for a, others in groups.items():
        src = snap(g, g.uid, coords[a][0], coords[a][1])
        prev = sssp(g, g.uid, src) if src is not None else None
        dsts = []
        for o in others:
            n = snap(g, g.uid, coords[o][0], coords[o][1])
            if prev is not None and n is not None and n != src and prev[n] != -1:
                dsts.append(n)
            else:
                straight.add(frozenset((a, o)))
        if dsts:
            paths.extend(build_chains(g, prev, src, dsts))
    return paths, straight


# =============================================================== 4. AFFICHAGE
CSS = """
<style>
.block-container{padding-top:1.6rem;max-width:1300px}
.hero{background:linear-gradient(120deg,#1b2a4e,#3d2c8d);color:#fff;border-radius:18px;
      padding:22px 28px;margin-bottom:14px}
.hero h1{margin:0;font-size:1.9rem;color:#fff}.hero p{margin:4px 0 0;opacity:.85}
.rc{background:#fff;border:1px solid #e6e8ef;border-radius:16px;padding:16px 18px;
    box-shadow:0 2px 10px rgba(20,30,60,.05);margin-bottom:6px}
.rc h3{margin:0;font-size:1.12rem;color:#1b2a4e;letter-spacing:.02em}
.sub{color:#6b7280;font-size:.85rem;margin:2px 0 10px}
.no{color:#4b5563}
.night{background:#2e1f6b;color:#e9e4ff;border-radius:999px;padding:1px 9px;font-size:.75rem}
.pill{background:#eef2ff;color:#3730a3;border-radius:999px;padding:1px 9px;font-size:.75rem}
.leg{font-size:.9rem;padding:4px 0}.wait{color:#b45309;font-size:.8rem;padding-left:14px}

/* ---- Explorer : liste de résultats + carte ---- */
.stat{text-align:center;font-weight:700;color:#334155;font-size:1.05rem;margin:2px 0 12px}
.stat .sep{color:#cbd5e1;margin:0 10px}
[class*="st-key-card_"]{background:#f1f6ff;border:1px solid #d6e4fb;border-radius:18px;
    padding:14px 16px 10px;margin-bottom:12px}
[class*="st-key-card_"] button{border:1px solid #b7d0f5;background:#fff;color:#0a58ca;
    border-radius:12px;font-weight:700;min-height:0;padding:3px 10px}
[class*="st-key-card_"] button:hover{border-color:#0a58ca;color:#0a58ca;background:#f8fbff}
.cname{font-weight:800;color:#0f172a;text-transform:uppercase;font-size:1.02rem;margin-bottom:8px}
.ol{font-size:.78rem;color:#64748b;margin:6px 0 2px}
.tchip{display:inline-block;background:#fff;border:1px solid #e2e6ee;border-radius:10px;
    padding:2px 10px;font-weight:700;font-size:.92rem;color:#1e293b;margin:0 6px 6px 0}
.rtitle{color:#64748b;font-weight:800;font-size:.78rem;letter-spacing:.03em;
    text-transform:uppercase;border-top:1px solid #dbe6f7;padding-top:12px;margin:8px 0 8px}
.dchip{display:inline-block;background:#fff;border:1px solid #b7d0f5;color:#0a58ca;
    border-radius:999px;padding:3px 13px;font-weight:700;font-size:.86rem;margin:3px 6px 3px 0}
.legend{display:flex;gap:18px;font-size:.82rem;color:#475569;margin-top:6px;justify-content:flex-end}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.rail{display:inline-block;width:18px;height:4px;border-radius:2px;margin-right:6px;
    vertical-align:middle;background:#3d2c8d}
</style>"""

esc = html.escape


def hm(ts):
    return ts.strftime("%H:%M")


def fdur(m):
    m = int(m)
    return f"{m // 60}h{m % 60:02d}"


def fdate(d):
    return f"{JOURS[d.weekday()]} {d.day} {MOIS[d.month - 1]}"


def stretch(fn, *args, **kwargs):
    """Appelle un widget en pleine largeur : `width="stretch"` (Streamlit récent),
    sinon `use_container_width=True` (anciennes versions)."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except (TypeError, st.errors.StreamlitAPIException):
        return fn(*args, use_container_width=True, **kwargs)


def _hash(*parts):
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:10]


def _toggle(store, key):
    """Ajoute/retire `key` d'un ensemble stocké dans la session."""
    s = set(st.session_state.get(store, set()))
    s ^= {key}
    st.session_state[store] = s


def returns_block(g, day, ckey):
    """Affiche, pour chaque couple (origine, destination) du résultat, les trajets
    inverses (destination → origine) signalés « OUI » à partir de `day`."""
    for (o, d), gp in g.groupby(["origine", "destination"], sort=False):
        st.markdown(f"<div class='rtitle'>↩ Retours vers {esc(o)}</div>", unsafe_allow_html=True)
        try:
            with st.spinner("Chargement des retours…"):
                ret = load_pair(d, o, day.isoformat())
        except requests.RequestException as e:
            st.error(f"Impossible de charger les retours : {e}")
            continue
        except (ValueError, KeyError) as e:
            st.error(f"Réponse de l'API invalide : {e}")
            continue
        if not ret.empty:
            # Le jour même, le retour doit partir après l'arrivée de l'aller.
            ret = ret[ret["dep"] > gp["arr"].min()]
        if ret.empty:
            st.markdown("<div class='sub'>Aucun retour gratuit signalé sur les 30 prochains jours "
                        "(à vérifier sur SNCF Connect).</div>", unsafe_allow_html=True)
            continue

        by_day = {}
        for r in ret.itertuples():
            by_day.setdefault(r.dep.date(), []).append(r)
        dates = sorted(by_day)
        more_key = _hash(ckey, o)
        show_all = more_key in st.session_state.get("open_more", set())
        shown = dates if show_all else dates[:RETURN_DATES_SHOWN]
        chips = "".join(
            f"<span class='dchip' title='{esc('Départs : ' + ', '.join(hm(r.dep) for r in by_day[x]))}'>"
            f"{fdate(x)}</span>" for x in shown)
        st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)
        if len(dates) > RETURN_DATES_SHOWN:
            n_more = len(dates) - RETURN_DATES_SHOWN
            st.button("Voir moins" if show_all else f"Voir plus ({n_more})",
                      key=f"more_{more_key}", on_click=_toggle, args=("open_more", more_key))

        with st.expander("Horaires des retours"):
            t = ret[["dep", "arr", "duree_min", "train_no", "nocturne"]].copy()
            t.insert(0, "Date", t["dep"].map(lambda x: fdate(x.date())))
            t["dep"], t["arr"] = t["dep"].dt.strftime("%H:%M"), t["arr"].dt.strftime("%H:%M")
            t["duree_min"] = t["duree_min"].map(fdur)
            t["nocturne"] = t["nocturne"].map({True: "🌙", False: ""})
            t.columns = ["Date", "Départ", "Arrivée", "Durée", "Train", "Nocturne"]
            stretch(st.dataframe, t, hide_index=True)


def result_card(name, g, ckey, day):
    """Carte d'un résultat : nom, horaires (puces) et bouton « Retours »."""
    g = g.sort_values("dep")
    opened = ckey in st.session_state.get("open_ret", set())
    multi = g["origine"].nunique() > 1
    chips = ""
    for o, go in g.groupby("origine", sort=False):
        if multi:
            chips += f"<div class='ol'>{esc(o)}</div>"
        for r in go.head(8).itertuples():
            tip = esc(f"→ {hm(r.arr)} · {fdur(r.duree_min)} · Train {r.train_no}")
            moon = "🌙 " if r.nocturne else ""
            chips += f"<span class='tchip' title='{tip}'>{moon}{hm(r.dep)}</span>"
        if len(go) > 8:
            chips += f"<span class='sub'>+ {len(go) - 8}</span>"
    with st.container(key=f"card_{ckey}"):
        left, right = st.columns([3, 1.3], vertical_alignment="top")
        left.markdown(f"<div class='cname'>{esc(name)}</div><div>{chips}</div>",
                      unsafe_allow_html=True)
        stretch(right.button, "Masquer ✕" if opened else "Retours →", key=f"ret_{ckey}",
                on_click=_toggle, args=("open_ret", ckey))
        if opened:
            returns_block(g, day, ckey)


def france_map(pairs, anchors, key, anchor_label, other_label):
    """pairs : DataFrame (origine, destination, n, premier). Renvoie la gare cliquée."""
    names = tuple(sorted(set(pairs["origine"]) | set(pairs["destination"])))
    coords, missing = resolve_all(names)

    # Réseau ferré : tracé réel ; repli sur des lignes droites si indisponible.
    rail, paths, straight = None, [], None
    try:
        with st.spinner("Calcul des tracés ferroviaires…"):
            rail = load_rail()
            if rail is not None:
                paths, straight = route_paths(rail, coords, pairs, set(anchors))
    except (requests.RequestException, ValueError, KeyError, TypeError, MemoryError):
        rail, paths, straight = None, [], None
    show_net = bool(rail) and st.session_state.get(f"{key}_net", False)

    pts, lines = [], []
    for n in names:
        if n in coords:
            lat, lon, meth = coords[n]
            is_anchor = n in anchors
            pts.append({"name": n, "lat": lat, "lon": lon, "meth": meth,
                        "info": anchor_label if is_anchor else
                        f"{int(pairs.loc[(pairs.origine == n) | (pairs.destination == n), 'n'].sum())} train(s)",
                        "color": [20, 20, 20, 240] if is_anchor else [13, 110, 253, 230],
                        "r": 9000 if is_anchor else 6000})
    for r in pairs.itertuples():
        if r.origine in coords and r.destination in coords:
            if straight is not None and frozenset((r.origine, r.destination)) not in straight:
                continue  # déjà dessiné sur le tracé réel
            a, b = coords[r.origine], coords[r.destination]
            lines.append({"src": [a[1], a[0]], "dst": [b[1], b[0]], "w": 1 + min(r.n, 3)})

    layers = []
    if show_net:
        layers.append(pdk.Layer("PathLayer", id="network", data=rail.background, get_path="path",
                                get_color=[140, 150, 175, 90], get_width=1, width_units="pixels",
                                width_min_pixels=1))
    if paths:
        layers.append(pdk.Layer("PathLayer", id="routes", data=paths, get_path="path",
                                get_color=ROUTE_COLOR, get_width="w", width_units="pixels",
                                width_min_pixels=1.5, cap_rounded=True, joint_rounded=True))
    if lines:
        layers.append(pdk.Layer("LineLayer", id="lines", data=lines, get_source_position="src",
                                get_target_position="dst", get_color=[120, 120, 130, 90],
                                get_width="w", width_units="pixels"))
    layers.append(pdk.Layer("ScatterplotLayer", id="stations", data=pts, get_position=["lon", "lat"],
                            get_fill_color="color", get_radius="r", radius_min_pixels=5,
                            pickable=True, stroked=True, get_line_color=[255, 255, 255],
                            line_width_min_pixels=1.5))
    deck = pdk.Deck(layers=layers, map_provider="carto", map_style=pdk.map_styles.CARTO_LIGHT,
                    initial_view_state=pdk.ViewState(latitude=46.6, longitude=2.4, zoom=4.8),
                    tooltip={"text": "{name}\n{info}"})
    clicked = None
    try:
        ev = stretch(st.pydeck_chart, deck, on_select="rerun", selection_mode="single-object",
                     key=key, height=PANEL_HEIGHT)
        objs = (ev.selection or {}).get("objects", {}).get("stations", []) if ev else []
        if objs:
            clicked = objs[0].get("name")
    except TypeError:  # version de Streamlit sans sélection sur la carte
        stretch(st.pydeck_chart, deck)
    rail_leg = "<span><span class='rail'></span>Tracé ferroviaire</span>" if paths else ""
    st.markdown(
        f"<div class='legend'>{rail_leg}"
        f"<span><span class='dot' style='background:#141414'></span>{anchor_label}</span>"
        f"<span><span class='dot' style='background:#0d6efd'></span>{other_label}</span></div>",
        unsafe_allow_html=True)
    if rail is not None:
        st.toggle("Afficher tout le réseau ferré", key=f"{key}_net")
        st.caption("Tracé = plus court chemin sur le réseau ferré national (SNCF Réseau, précision "
                   "~100 m) ; le parcours réel d'un train peut différer. Cliquez sur une gare "
                   "pour filtrer les résultats.")
    else:
        st.caption("Tracé ferroviaire indisponible : lignes droites = représentation simplifiée. "
                   "Cliquez sur une gare pour filtrer les résultats.")
    if missing:
        with st.expander(f"{len(missing)} gare(s) non localisée(s) sur la carte"):
            st.write(", ".join(missing))
            st.caption("Ajoutez-les dans MANUAL_COORDS (app.py) si besoin.")
    return clicked


# =============================================================== 5. PAGES
def header(sub):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"<div class='hero'><h1>🚄 TGV MAX Explorer</h1><p>{sub}</p></div>",
                unsafe_allow_html=True)


def get_data(day):
    with st.spinner("Chargement des trains TGV MAX…"):
        try:
            df, truncated = load_day(day.isoformat())
        except requests.RequestException as e:
            st.error(f"Impossible de joindre l'API SNCF Open Data : {e}")
            return None
        except (ValueError, KeyError) as e:
            st.error(f"Réponse de l'API invalide : {e}")
            return None
    if truncated:
        st.warning("Limite de l'API atteinte : certains résultats peuvent manquer.")
    if df.empty:
        st.info("Aucun trajet MAX signalé pour cette date (date hors période publiée ?).")
        return None
    return df


def page_explorer(df, day):
    direction = st.radio("Sens de recherche", ["Depuis une gare", "Vers une destination"],
                         horizontal=True, label_visibility="collapsed")
    origins_all = sorted(df["origine"].unique())
    dests_all = sorted(df["destination"].unique())
    if direction == "Depuis une gare":
        default = [o for o in origins_all if o.upper().startswith("PARIS")][:1]
        anchors = st.multiselect("Gare(s) de départ", origins_all, default=default,
                                 placeholder="Tapez pour rechercher une gare…")
        sub, key = df[df["origine"].isin(anchors)], "destination"
        anchor_label, other_label = "Gare de départ", "Gare d'arrivée"
    else:
        target = st.selectbox("Destination", dests_all, index=None,
                              placeholder="Tapez pour rechercher une destination…")
        anchors = [target] if target else []
        sub, key = df[df["destination"] == target], "origine"
        anchor_label, other_label = "Gare d'arrivée", "Gare de départ"
    if not anchors:
        st.info("Sélectionnez une gare pour commencer.")
        return

    with st.expander("Filtres et tri", expanded=False):
        f1, f2, f3 = st.columns(3)
        hours = f1.slider("Plage de départ (h)", 0, 24, (0, 24))
        night_only = f1.toggle("🌙 Horaires nocturnes uniquement")
        maxd = int(sub["duree_min"].max()) if not sub.empty else 600
        max_dur = f2.slider("Durée maximale (min)", 30, max(maxd, 30), max(maxd, 30), step=15)
        if direction == "Vers une destination":
            pick = f2.multiselect("Limiter aux gares d'origine", sorted(sub["origine"].unique()))
            if pick:
                sub = sub[sub["origine"].isin(pick)]
        sort = f3.selectbox("Trier par", ["Heure de départ", "Durée", "Nombre de trains", "Ordre alphabétique"])
        f3.caption("Tous les trajets du jeu de données sont des trajets directs ; "
                   "les correspondances sont dans l'onglet dédié.")
    h = sub["dep"].dt.hour
    sub = sub[(h >= hours[0]) & (h < hours[1]) & (sub["duree_min"] <= max_dur)]
    if night_only:
        sub = sub[sub["nocturne"]]

    fkey = f"focus_{direction}"
    focus = st.session_state.get(fkey)
    if sub.empty:
        st.warning("Aucun trajet ne correspond à ces critères.")
        return

    pairs = (sub.groupby(["origine", "destination"])
             .agg(n=("train_no", "size"), premier=("dep", "min")).reset_index())
    pairs["premier"] = pairs["premier"].dt.strftime("%H:%M")

    left, right = st.columns([0.42, 0.58], gap="medium")

    # La carte est évaluée en premier : un clic met à jour `focus` avant le rendu de la liste.
    with right:
        clicked = france_map(pairs, set(anchors), key=f"map_{direction}",
                             anchor_label=anchor_label, other_label=other_label)
        if clicked and clicked not in anchors and clicked != focus:
            st.session_state[fkey] = focus = clicked

    with left:
        label = "destinations" if key == "destination" else "origines"
        n_night = int(sub["nocturne"].sum())
        night = f"<span class='sep'>|</span>🌙 <b>{n_night}</b> nocturne(s)" if n_night else ""
        st.markdown(
            f"<div class='stat'>🚆 <b>{sub[key].nunique()}</b> {label}"
            f"<span class='sep'>|</span><b>{len(sub)}</b> trains TGVmax réservables{night}</div>",
            unsafe_allow_html=True)
        show = sub
        if focus and focus in set(sub[key]):
            st.markdown(f"Filtré sur **{focus}**")
            if st.button("✕ Afficher toutes les gares"):
                st.session_state[fkey] = None
                st.rerun()
            show = sub[sub[key] == focus]
        groups = list(show.groupby(key))
        order = {
            "Heure de départ": lambda kv: kv[1]["dep"].min(),
            "Durée": lambda kv: kv[1]["duree_min"].min(),
            "Nombre de trains": lambda kv: -len(kv[1]),
            "Ordre alphabétique": lambda kv: kv[0],
        }[sort]
        groups.sort(key=order)
        with st.container(height=PANEL_HEIGHT, border=False):
            for name, g in groups:
                result_card(name, g, _hash(direction, day, name), day)


def page_connections(df, day):
    st.subheader("Correspondances (bêta)")
    st.caption("Fonctionnalité expérimentale : une correspondance trouvée dans les données "
               "n'est ni garantie ni protégée en cas de retard. Seuls les trains de la date "
               "choisie sont pris en compte ; le changement se fait dans une gare au libellé identique.")
    origins = sorted(df["origine"].unique())
    dests = sorted(df["destination"].unique())
    c1, c2 = st.columns(2)
    start = c1.selectbox("Gare de départ", origins, index=None, placeholder="Rechercher…")
    end = c2.selectbox("Destination finale", dests, index=None, placeholder="Rechercher…")
    c3, c4, c5, c6 = st.columns(4)
    max_corr = c3.selectbox("Correspondances max", [0, 1, 2], index=1)
    min_wait = c4.number_input("Attente min (min)", 5, 240, 20, step=5)
    max_wait = c5.number_input("Attente max (min)", 10, 720, 180, step=15)
    max_total = c6.number_input("Durée totale max (h)", 1, 24, 12)
    if not (start and end):
        st.info("Choisissez une gare de départ et une destination finale.")
        return
    if start == end:
        st.warning("Le départ et la destination sont identiques.")
        return
    if min_wait > max_wait:
        st.warning("L'attente minimale dépasse l'attente maximale.")
        return
    with st.spinner("Recherche des itinéraires…"):
        its = find_itineraries(df, start, end, max_corr + 1, min_wait, max_wait,
                               timedelta(hours=max_total))
    if not its:
        st.warning("Aucun itinéraire trouvé avec ces paramètres. Essayez d'élargir l'attente "
                   "ou d'autoriser une correspondance de plus.")
        return
    st.success(f"{len(its)} itinéraire(s) trouvé(s) — classés par durée totale puis nombre de changements.")
    for path in its[:30]:
        total = int((path[-1].arr - path[0].dep).total_seconds() // 60)
        nc = len(path) - 1
        label = "Direct" if nc == 0 else f"{nc} correspondance(s)"
        night = any(p.nocturne for p in path)
        body = ""
        for i, p in enumerate(path):
            if i:
                w = int((p.dep - path[i - 1].arr).total_seconds() // 60)
                warn = " ⚠️ libellé regroupant plusieurs gares : changement de gare possible" \
                    if "INTRAMUROS" in norm(p.origine) else ""
                body += f"<div class='wait'>⏱ Correspondance à {esc(p.origine)} : {fdur(w)}{warn}</div>"
            body += (f"<div class='leg'><b>{hm(p.dep)}</b> {esc(p.origine)} → <b>{hm(p.arr)}</b> "
                     f"{esc(p.destination)} <span class='no'>· Train {esc(p.train_no)} · "
                     f"{fdur(p.duree_min)}</span></div>")
        badge = " <span class='night'>🌙 horaire nocturne</span>" if night else ""
        st.markdown(
            f"<div class='rc'><h3>{hm(path[0].dep)} → {hm(path[-1].arr)} · {fdur(total)}</h3>"
            f"<div class='sub'><span class='pill'>{label}</span>{badge}</div>{body}</div>",
            unsafe_allow_html=True)


def page_trajet(df, day):
    st.subheader("Trajet d'une gare à une autre")
    st.caption("Trains directs signalés « OUI » entre deux gares, à la date choisie puis sur les "
               "30 prochains jours. Pour un trajet avec changement, voir l'onglet Correspondances.")
    origins = sorted(df["origine"].unique())
    dests = sorted(df["destination"].unique())
    c1, c2 = st.columns(2)
    o = c1.selectbox("Gare d'origine", origins, index=None, placeholder="Rechercher…", key="tr_o")
    d = c2.selectbox("Gare de destination", dests, index=None, placeholder="Rechercher…", key="tr_d")
    if not (o and d):
        st.info("Choisissez une gare d'origine et une gare de destination.")
        return
    if o == d:
        st.warning("L'origine et la destination sont identiques.")
        return

    sub = df[(df["origine"] == o) & (df["destination"] == d)].sort_values("dep")
    st.markdown(f"#### {esc(o)} → {esc(d)} · {fdate(day)}")
    if sub.empty:
        st.warning("Aucun train direct signalé sur ce trajet pour cette date.")
    else:
        st.success(f"{len(sub)} train(s) disponible(s) ce jour-là.")
        for r in sub.itertuples():
            plus = " <small>+1</small>" if r.overnight else ""
            badge = " <span class='night'>🌙 horaire nocturne</span>" if r.nocturne else ""
            st.markdown(
                f"<div class='rc'><h3>{hm(r.dep)} → {hm(r.arr)}{plus} · {fdur(r.duree_min)}</h3>"
                f"<div class='sub'>Train {esc(r.train_no)}{badge}</div></div>",
                unsafe_allow_html=True)

    try:
        with st.spinner("Recherche sur les autres dates…"):
            ret = load_pair(o, d, day.isoformat())
    except requests.RequestException as e:
        st.error(f"Impossible de charger les autres dates : {e}")
        return
    except (ValueError, KeyError) as e:
        st.error(f"Réponse de l'API invalide : {e}")
        return
    if not ret.empty:
        ret = ret[ret["dep"].dt.date != day]
    if ret.empty:
        st.caption("Aucune autre date signalée sur les 30 prochains jours.")
        return
    by_day = {}
    for r in ret.itertuples():
        by_day.setdefault(r.dep.date(), []).append(hm(r.dep))
    st.markdown("**Autres dates disponibles**")
    chips = "".join(f"<span class='dchip'>{fdate(x)} · {', '.join(t)}</span>"
                    for x, t in sorted(by_day.items()))
    st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)


def main():
    with st.sidebar:
        st.markdown("### 🚄 TGV MAX Explorer")
        page = st.radio("Navigation", ["🔎 Explorer", "🔀 Correspondances (bêta)", "🚉 Trajet"],
                        label_visibility="collapsed")
        day = st.date_input("Date du trajet", value=date.today(), format="DD/MM/YYYY")
        if st.button("↻ Recharger les données"):
            st.cache_data.clear()
    header(f"Disponibilités MAX signalées le {day.strftime('%d/%m/%Y')}")
    df = get_data(day)
    if df is None:
        return
    if page.startswith("🔎"):
        page_explorer(df, day)
    elif page.startswith("🔀"):
        page_connections(df, day)
    else:
        page_trajet(df, day)


main()
