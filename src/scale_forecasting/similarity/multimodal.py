"""Multimodal text n-gram LSA, external embedding, Gower attribute, and hierarchy LCA similarity."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ..config_schema import RunConfig
from ..errors import get_logger
from .kernels import project_to_psd_similarity as _project_to_psd_similarity

_log = get_logger(__name__)


_DEFAULT_TEXT_CANDIDATE_COLS: tuple[str, ...] = (
    "item_description",
    "product_title",
    "description",
    "title",
    "product_name",
    "item_name",
    "tags",
)
_DEFAULT_ATTR_CANDIDATE_COLS: tuple[str, ...] = (
    "brand",
    "pack_size",
    "size",
    "price_tier",
    "perishable",
    "flavor",
    "color",
    "material",
    "segment",
)
_DEFAULT_HIER_CANDIDATE_COLS: tuple[str, ...] = (
    "department",
    "category",
    "subcategory",
    "class",
    "subclass",
    "aisle",
)
_WORD_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _normalize_col_list(
    cols: Sequence[str] | str | None,
    available_cols: Sequence[str],
) -> list[str]:
    """Normalize a column name or sequence into a deduplicated list in ``available_cols``."""
    if cols is None:
        return []
    raw_list = [cols] if isinstance(cols, str) else [str(c) for c in cols]
    avail_set = set(available_cols)
    out: list[str] = []
    for c in raw_list:
        if c in avail_set and c not in out:
            out.append(c)
    return out


def _extract_series_metadata(
    panel_df: pd.DataFrame | Mapping[str, Any] | None,
    series_ids: Sequence[str],
    *,
    cfg: RunConfig | None = None,
    ts_id_col: str = "ts_id",
) -> pd.DataFrame:
    """Extract a single metadata row per ``ts_id`` indexed in ``series_ids`` order."""
    if (
        panel_df is None
        or not isinstance(panel_df, pd.DataFrame)
        or panel_df.empty
        or len(series_ids) == 0
    ):
        return pd.DataFrame(index=pd.Index(list(series_ids), name="ts_id"))

    eff_ts_col = ts_id_col
    if cfg is not None and ts_id_col == "ts_id" and cfg.data.ts_id_col in panel_df.columns:
        eff_ts_col = cfg.data.ts_id_col
    if eff_ts_col not in panel_df.columns:
        return pd.DataFrame(index=pd.Index(list(series_ids), name="ts_id"))

    meta_cols = [c for c in panel_df.columns if c != eff_ts_col]
    if not meta_cols:
        return pd.DataFrame(index=pd.Index(list(series_ids), name="ts_id"))

    rows_by_id: dict[str, dict[str, Any]] = {}
    for raw_id, grp in panel_df.groupby(eff_ts_col, sort=False):
        sid = str(raw_id)
        row_dict: dict[str, Any] = {}
        for col in meta_cols:
            non_na = grp[col].dropna()
            row_dict[col] = non_na.iloc[0] if not non_na.empty else None
        rows_by_id[sid] = row_dict

    ordered_rows = [rows_by_id.get(sid, dict.fromkeys(meta_cols)) for sid in series_ids]
    return pd.DataFrame(ordered_rows, index=pd.Index(list(series_ids), name="ts_id"))


def _count_valid_panel_obs(
    panel_df: pd.DataFrame | Mapping[str, Any] | None,
    series_ids: Sequence[str],
    *,
    cfg: RunConfig | None = None,
    ts_id_col: str = "ts_id",
    target_col: str = "y",
) -> dict[str, int]:
    """Count the number of finite target observations per series in the raw panel."""
    counts = {str(sid): 2 for sid in series_ids}
    if panel_df is None:
        return counts
    if isinstance(panel_df, Mapping) and not isinstance(panel_df, pd.DataFrame):
        for k, v in panel_df.items():
            arr = np.asarray(v, dtype=np.float64).reshape(-1)
            counts[str(k)] = int(np.count_nonzero(np.isfinite(arr)))
        return counts
    if panel_df.empty:
        return counts

    eff_ts_col = ts_id_col
    eff_target_col = target_col
    if cfg is not None:
        if ts_id_col == "ts_id" and cfg.data.ts_id_col in panel_df.columns:
            eff_ts_col = cfg.data.ts_id_col
        if target_col == "y" and cfg.data.target_col in panel_df.columns:
            eff_target_col = cfg.data.target_col
    if eff_target_col not in panel_df.columns:
        for fallback in ("y", "yhat", "value", "target"):
            if fallback in panel_df.columns:
                eff_target_col = fallback
                break
        else:
            return counts
    if eff_ts_col not in panel_df.columns:
        vals = pd.to_numeric(panel_df[eff_target_col], errors="coerce").to_numpy(dtype=np.float64)
        for sid in series_ids:
            counts[str(sid)] = int(np.count_nonzero(np.isfinite(vals)))
        return counts

    for raw_id, grp in panel_df.groupby(eff_ts_col, sort=False):
        sid = str(raw_id)
        if sid in counts:
            vals = pd.to_numeric(grp[eff_target_col], errors="coerce").to_numpy(dtype=np.float64)
            counts[sid] = int(np.count_nonzero(np.isfinite(vals)))
    return counts


def _compute_text_ngram_lsa_similarity(texts: Sequence[str]) -> np.ndarray:
    """Compute word 1-2 gram + character 3-4 gram sublinear TF-IDF + truncated SVD LSA cosine
    similarity in :math:`[0, 1]`."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)

    doc_tokens: list[dict[str, float]] = []
    vocab_index: dict[str, int] = {}

    for raw_text in texts:
        words = _WORD_TOKEN_PATTERN.findall(str(raw_text or "").lower())
        counts: dict[str, float] = {}
        for w in words:
            tok_w1 = f"w1:{w}"
            counts[tok_w1] = counts.get(tok_w1, 0.0) + 1.0
            padded = f"#{w}#"
            plen = len(padded)
            for k in range(max(0, plen - 2)):
                c3 = f"c3:{padded[k : k + 3]}"
                counts[c3] = counts.get(c3, 0.0) + 0.35
            for k in range(max(0, plen - 3)):
                c4 = f"c4:{padded[k : k + 4]}"
                counts[c4] = counts.get(c4, 0.0) + 0.50
        for idx in range(len(words) - 1):
            tok_w2 = f"w2:{words[idx]}_{words[idx + 1]}"
            counts[tok_w2] = counts.get(tok_w2, 0.0) + 1.25
        for tok in counts:
            if tok not in vocab_index:
                vocab_index[tok] = len(vocab_index)
        doc_tokens.append(counts)

    v_size = len(vocab_index)
    if v_size == 0:
        return np.eye(n, dtype=np.float64)

    tf_mat = np.zeros((n, v_size), dtype=np.float64)
    for i, counts in enumerate(doc_tokens):
        for tok, cnt in counts.items():
            if cnt > 0.0:
                tf_mat[i, vocab_index[tok]] = 1.0 + math.log(1.0 + cnt)

    df_vec = np.count_nonzero(tf_mat > 0.0, axis=0).astype(np.float64)
    idf_vec = np.log((1.0 + float(n)) / (1.0 + df_vec)) + 1.0
    tfidf = tf_mat * idf_vec[None, :]
    row_norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    tfidf_norm = np.where(row_norms > 1e-12, tfidf / np.maximum(row_norms, 1e-12), 0.0)

    sim_tfidf = np.clip(tfidf_norm @ tfidf_norm.T, 0.0, 1.0)
    np.fill_diagonal(sim_tfidf, 1.0)

    if min(n, v_size) >= 3:
        try:
            u_mat, s_vals, _ = np.linalg.svd(tfidf_norm, full_matrices=False)
            k_dim = min(16, max(2, n - 1), s_vals.size)
            lsa_proj = u_mat[:, :k_dim] * s_vals[:k_dim]
            lsa_norms = np.linalg.norm(lsa_proj, axis=1, keepdims=True)
            lsa_unit = np.where(lsa_norms > 1e-12, lsa_proj / np.maximum(lsa_norms, 1e-12), 0.0)
            sim_lsa = np.clip(lsa_unit @ lsa_unit.T, 0.0, 1.0)
            # Gate LSA by lexical/subword overlap so completely disjoint texts stay near 0.0
            gate = np.clip(sim_tfidf / 0.12, 0.0, 1.0)
            sim_text = 0.70 * sim_tfidf + 0.30 * (sim_lsa * gate)
        except np.linalg.LinAlgError:
            sim_text = sim_tfidf
    else:
        sim_text = sim_tfidf

    sim_text = np.clip(0.5 * (sim_text + sim_text.T), 0.0, 1.0)
    np.fill_diagonal(sim_text, 1.0)
    return sim_text


def _compute_embedding_col_similarity(
    meta_df: pd.DataFrame,
    embedding_col: str | None,
) -> tuple[np.ndarray, bool]:
    """Parse a precomputed/LLM vector column and return its cosine similarity matrix."""
    n = len(meta_df)
    if embedding_col is None or embedding_col not in meta_df.columns or n == 0:
        return np.eye(n, dtype=np.float64), False

    parsed_vecs: list[np.ndarray | None] = []
    max_dim = 0
    for val in meta_df[embedding_col].tolist():
        if val is None or (isinstance(val, float) and math.isnan(val)):
            parsed_vecs.append(None)
            continue
        try:
            if isinstance(val, str):
                s_val = val.strip()
                arr_raw = (
                    json.loads(s_val)
                    if s_val.startswith("[")
                    else [float(x) for x in s_val.replace(",", " ").split() if x.strip()]
                )
                vec = np.asarray(arr_raw, dtype=np.float64).reshape(-1)
            else:
                vec = np.asarray(val, dtype=np.float64).reshape(-1)
            if vec.size > 0 and np.all(np.isfinite(vec)):
                parsed_vecs.append(vec)
                max_dim = max(max_dim, int(vec.size))
            else:
                parsed_vecs.append(None)
        except (ValueError, TypeError, json.JSONDecodeError):
            parsed_vecs.append(None)

    if max_dim == 0 or all(v is None for v in parsed_vecs):
        return np.eye(n, dtype=np.float64), False

    emb_mat = np.zeros((n, max_dim), dtype=np.float64)
    for idx, parsed_v in enumerate(parsed_vecs):
        if parsed_v is not None:
            emb_mat[idx, : parsed_v.size] = parsed_v
    norms = np.linalg.norm(emb_mat, axis=1, keepdims=True)
    unit_emb = np.where(norms > 1e-12, emb_mat / np.maximum(norms, 1e-12), 0.0)
    sim_emb = np.clip(unit_emb @ unit_emb.T, 0.0, 1.0)
    np.fill_diagonal(sim_emb, 1.0)
    return sim_emb, True


def _compute_attribute_gower_similarity(
    meta_df: pd.DataFrame,
    attr_cols: Sequence[str],
) -> tuple[np.ndarray, bool]:
    """Compute mixed numeric range-normalized + categorical/multi-token Jaccard Gower similarity."""
    n = len(meta_df)
    eff_cols = [c for c in attr_cols if c in meta_df.columns]
    if not eff_cols or n == 0:
        return np.eye(n, dtype=np.float64), False

    col_sims: list[np.ndarray] = []
    for col in eff_cols:
        series_col = meta_df[col]
        non_na = series_col.dropna()
        if non_na.empty:
            continue

        is_bool = pd.api.types.is_bool_dtype(series_col) or all(
            isinstance(x, (bool, np.bool_)) for x in non_na.tolist()
        )
        num_conv = pd.to_numeric(series_col, errors="coerce")
        is_numeric = (not is_bool) and int(num_conv.notna().sum()) == len(non_na)

        c_mat = np.zeros((n, n), dtype=np.float64)
        if is_numeric:
            vals = num_conv.to_numpy(dtype=np.float64)
            finite = np.isfinite(vals)
            v_min = float(np.nanmin(vals)) if np.any(finite) else 0.0
            v_max = float(np.nanmax(vals)) if np.any(finite) else 0.0
            v_range = v_max - v_min
            for i in range(n):
                c_mat[i, i] = 1.0
                for j in range(i + 1, n):
                    if not (finite[i] and finite[j]):
                        s_ij = 0.0
                    elif v_range > 1e-12:
                        s_ij = float(np.clip(1.0 - abs(vals[i] - vals[j]) / v_range, 0.0, 1.0))
                    else:
                        s_ij = 1.0
                    c_mat[i, j] = c_mat[j, i] = s_ij
        else:
            raw_list = series_col.tolist()
            for i in range(n):
                c_mat[i, i] = 1.0
                vi = raw_list[i]
                for j in range(i + 1, n):
                    vj = raw_list[j]
                    if vi is None or vj is None or pd.isna(vi) or pd.isna(vj):
                        s_ij = 0.0
                    else:
                        si = str(vi).strip().lower()
                        sj = str(vj).strip().lower()
                        if si == sj:
                            s_ij = 1.0
                        else:
                            ti = set(_WORD_TOKEN_PATTERN.findall(si))
                            tj = set(_WORD_TOKEN_PATTERN.findall(sj))
                            if len(ti) > 1 or len(tj) > 1:
                                union_len = len(ti | tj)
                                s_ij = (
                                    float(len(ti & tj)) / float(union_len) if union_len > 0 else 0.0
                                )
                            else:
                                s_ij = 0.0
                    c_mat[i, j] = c_mat[j, i] = s_ij
        col_sims.append(c_mat)

    if not col_sims:
        return np.eye(n, dtype=np.float64), False

    avg_sim = np.mean(np.stack(col_sims, axis=0), axis=0)
    avg_sim = np.clip(0.5 * (avg_sim + avg_sim.T), 0.0, 1.0)
    np.fill_diagonal(avg_sim, 1.0)
    return avg_sim, True


def _compute_semantic_similarity_matrix(
    series_ids: Sequence[str],
    meta_df: pd.DataFrame,
    *,
    text_cols: Sequence[str] | str | None = None,
    embedding_col: str | None = None,
    attribute_cols: Sequence[str] | str | None = None,
) -> tuple[np.ndarray, bool]:
    """Compute fused semantic similarity :math:`\\mathbf{S}_{\\text{sem}} \\in [0, 1]^{N \\times N}`
    across ``text_cols``, ``embedding_col``, and ``attribute_cols``."""
    n = len(series_ids)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64), False
    if meta_df.empty:
        return np.eye(n, dtype=np.float64), False

    eff_text_cols = _normalize_col_list(text_cols, list(meta_df.columns))
    eff_attr_cols = _normalize_col_list(attribute_cols, list(meta_df.columns))

    weighted_mats: list[tuple[float, np.ndarray]] = []
    if eff_text_cols:
        texts: list[str] = []
        for sid in series_ids:
            parts: list[str] = []
            for col in eff_text_cols:
                val = meta_df.loc[sid, col] if sid in meta_df.index else None
                if val is not None and not pd.isna(val) and str(val).strip():
                    parts.append(str(val).strip())
            texts.append(" ".join(parts))
        if any(bool(t) for t in texts):
            s_text = _compute_text_ngram_lsa_similarity(texts)
            weighted_mats.append((0.65, s_text))

    s_emb, has_emb = _compute_embedding_col_similarity(meta_df, embedding_col)
    if has_emb:
        weighted_mats.append((0.50, s_emb))

    if eff_attr_cols:
        s_attr, has_attr = _compute_attribute_gower_similarity(meta_df, eff_attr_cols)
        if has_attr:
            weighted_mats.append((0.35, s_attr))

    if not weighted_mats:
        return np.eye(n, dtype=np.float64), False

    w_total = sum(w for w, _ in weighted_mats)
    fused_sem = np.zeros((n, n), dtype=np.float64)
    for w, mat in weighted_mats:
        fused_sem = fused_sem + w * mat
    fused_sem = fused_sem / max(w_total, 1e-9)
    return _project_to_psd_similarity(fused_sem), True


def _compute_hierarchy_lca_matrix(
    series_ids: Sequence[str],
    meta_df: pd.DataFrame,
    *,
    hierarchy_cols: Sequence[str] | str | None = None,
    cfg: RunConfig | None = None,
) -> tuple[np.ndarray, bool]:
    """Compute Wu-Palmer Lowest Common Ancestor (``LCA``) tree proximity
    :math:`S_{\\text{hier}}(i, j) = 2 \\cdot \\text{depth}(\\text{LCA}) /`
    :math:`(\\text{depth}(i) + \\text{depth}(j))`."""
    n = len(series_ids)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64), False
    if meta_df.empty:
        return np.eye(n, dtype=np.float64), False

    raw_hier: list[str] = []
    if hierarchy_cols is not None:
        raw_hier = (
            [hierarchy_cols]
            if isinstance(hierarchy_cols, str)
            else [str(c) for c in hierarchy_cols]
        )
    elif cfg is not None and cfg.hierarchy.levels:
        for lvl in cfg.hierarchy.levels:
            for c in lvl:
                if c not in raw_hier:
                    raw_hier.append(str(c))

    eff_hier_cols = _normalize_col_list(raw_hier, list(meta_df.columns))
    if not eff_hier_cols:
        return np.eye(n, dtype=np.float64), False

    paths: list[list[str]] = []
    for sid in series_ids:
        path_i: list[str] = []
        for col in eff_hier_cols:
            val = meta_df.loc[sid, col] if sid in meta_df.index else None
            if val is not None and not pd.isna(val) and str(val).strip():
                path_i.append(str(val).strip().lower())
            else:
                break
        paths.append(path_i)

    if all(len(p) == 0 for p in paths):
        return np.eye(n, dtype=np.float64), False

    hier_mat = np.eye(n, dtype=np.float64)
    for i in range(n):
        pi = paths[i]
        di = len(pi)
        for j in range(i + 1, n):
            pj = paths[j]
            dj = len(pj)
            if di == 0 or dj == 0:
                s_ij = 0.0
            else:
                lca_depth = 0
                for va, vb in zip(pi, pj, strict=False):
                    if va == vb:
                        lca_depth += 1
                    else:
                        break
                s_ij = (2.0 * float(lca_depth)) / float(di + dj)
            hier_mat[i, j] = hier_mat[j, i] = s_ij

    return _project_to_psd_similarity(hier_mat), True


DEFAULT_TEXT_CANDIDATE_COLS = _DEFAULT_TEXT_CANDIDATE_COLS
DEFAULT_ATTR_CANDIDATE_COLS = _DEFAULT_ATTR_CANDIDATE_COLS
DEFAULT_HIER_CANDIDATE_COLS = _DEFAULT_HIER_CANDIDATE_COLS
WORD_TOKEN_PATTERN = _WORD_TOKEN_PATTERN
normalize_col_list = _normalize_col_list
extract_series_metadata = _extract_series_metadata
count_valid_panel_obs = _count_valid_panel_obs
compute_text_ngram_lsa_similarity = _compute_text_ngram_lsa_similarity
compute_embedding_col_similarity = _compute_embedding_col_similarity
compute_attribute_gower_similarity = _compute_attribute_gower_similarity
compute_semantic_similarity_matrix = _compute_semantic_similarity_matrix
compute_hierarchy_lca_matrix = _compute_hierarchy_lca_matrix
