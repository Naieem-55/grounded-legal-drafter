"""Streamlit UI for the PSL document → grounded draft → edit loop.

Pages:
1. Ingest — upload one or more files under a case_id.
2. Draft — view sections with per-sentence citations, inspect evidence.
3. Edit — edit each section, save, automatically capture + learn patterns.
4. Patterns — inspect learned operator preferences.
"""
from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="PSL Legal Drafter", layout="wide")
st.title("Pearson Specter Litt — Document → Grounded Draft → Edit Loop")


def _api_get(path: str, **kwargs):
    r = requests.get(f"{API_BASE}{path}", timeout=120, **kwargs)
    r.raise_for_status()
    return r.json()


def _api_post(path: str, json=None, files=None, data=None):
    r = requests.post(f"{API_BASE}{path}", json=json, files=files, data=data,
                      timeout=600)
    r.raise_for_status()
    return r.json()


def _evidence_popover(chunk_id: str) -> None:
    try:
        ev = _api_get(f"/evidence/{chunk_id}")
    except Exception as e:
        st.warning(f"Could not fetch evidence: {e}")
        return
    st.markdown(f"**doc:** `{ev['doc_id']}`  •  **page:** {ev['page']}  "
                f"•  **span:** {ev['char_span']}  "
                f"•  **type:** {ev['source_type']}")
    st.code(ev["text"][:1200])


tabs = st.tabs(["Ingest", "Cases", "Draft", "Edit", "Patterns", "About"])


with tabs[0]:
    st.subheader("Upload documents")
    case_id = st.text_input("case_id", value="pearson_v_darby")
    files = st.file_uploader(
        "Upload files (PDF / PNG / JPG / TXT). Multiple allowed.",
        type=["pdf", "png", "jpg", "jpeg", "tiff", "bmp", "txt", "md"],
        accept_multiple_files=True,
    )
    llm_fill = st.checkbox("Use LLM field-fill on misses", value=False)
    if st.button("Ingest", disabled=not files):
        for f in files:
            with st.spinner(f"Ingesting {f.name}..."):
                try:
                    res = _api_post(
                        "/ingest",
                        files={"file": (f.name, f.getvalue())},
                        data={"case_id": case_id, "llm_fill": str(llm_fill)},
                    )
                    st.success(f"{f.name}: {res['pages']} pages, "
                               f"{res['chunks']} chunks")
                    st.json(res.get("fields", {}))
                    if res.get("notes"):
                        for n in res["notes"]:
                            st.info(n)
                except Exception as e:
                    st.error(f"{f.name} failed: {e}")


with tabs[1]:
    st.subheader("Cases")
    try:
        cases = _api_get("/cases").get("cases", [])
    except Exception as e:
        st.error(f"API unreachable: {e}")
        cases = []
    if not cases:
        st.info("No cases yet. Ingest some documents.")
    else:
        for c in cases:
            st.markdown(f"### `{c}`")
            try:
                docs = _api_get(f"/case/{c}/documents")["documents"]
            except Exception as e:
                st.warning(f"Could not list docs: {e}")
                continue
            for d in docs:
                with st.expander(f"📄 {d['filename']} — {d['pages']} pages"):
                    st.json({"doc_id": d["doc_id"], "fields": d["fields"],
                             "notes": d["notes"]})


with tabs[2]:
    st.subheader("Draft case fact summary")
    draft_case = st.text_input("case_id for draft", value="pearson_v_darby",
                                key="draft_case")
    use_rerank = st.checkbox("Use cross-encoder rerank", value=True)
    if st.button("Generate draft", key="gen_btn"):
        with st.spinner("Drafting..."):
            try:
                res = _api_post(
                    "/draft", json={"case_id": draft_case,
                                    "use_rerank": use_rerank},
                )
                st.session_state["last_draft"] = res
                st.success(
                    f"Draft {res['draft_id']} created. "
                    f"supported_ratio={res['stats']['supported_ratio']:.2f}"
                )
            except Exception as e:
                st.error(f"Failed: {e}")

    draft = st.session_state.get("last_draft")
    if draft:
        st.markdown("---")
        st.markdown(f"**Draft ID:** `{draft['draft_id']}`")
        st.json(draft["stats"])
        for sec in draft["draft"]["sections"]:
            st.markdown(f"### {sec['name']}")
            if sec.get("insufficient_evidence"):
                st.warning("Insufficient evidence — section left blank.")
                continue
            for i, sent in enumerate(sec.get("sentences", []), start=1):
                tag = "✅" if sent.get("supported") else "⚠️"
                flags = " ".join(sent.get("flags", []))
                st.write(f"{tag} **{i}.** {sent['text']}  _{flags}_")
                if sent.get("evidence"):
                    cols = st.columns(min(len(sent["evidence"]), 3))
                    for j, ev in enumerate(sent["evidence"]):
                        with cols[j % len(cols)]:
                            with st.expander(
                                f"📎 evidence {j+1} — p.{ev['page']} "
                                f"[{ev['chunk_id'][:10]}…]"
                            ):
                                _evidence_popover(ev["chunk_id"])


with tabs[3]:
    st.subheader("Edit + Save → Learn")
    draft_for_edit = st.session_state.get("last_draft")
    if not draft_for_edit:
        st.info("Generate a draft on the Draft tab first.")
    else:
        sections = draft_for_edit["draft"]["sections"]
        edited_sections: list[dict] = []
        for sec in sections:
            st.markdown(f"### {sec['name']}")
            new_sents: list[dict] = []
            for i, sent in enumerate(sec.get("sentences", [])):
                key = f"edit_{sec['name']}_{i}"
                txt = st.text_area(f"sentence {i+1}", value=sent["text"],
                                    key=key, height=70)
                if txt.strip():
                    new_sents.append({"text": txt, "evidence": sent["evidence"]})
            extra_key = f"extra_{sec['name']}"
            extra = st.text_area(
                f"➕ add new sentences to '{sec['name']}' "
                "(one per line, optional)",
                key=extra_key, height=60,
            )
            for line in (extra or "").split("\n"):
                if line.strip():
                    new_sents.append({"text": line.strip(), "evidence": []})
            edited_sections.append({
                "name": sec["name"],
                "sentences": new_sents,
                "insufficient_evidence": sec.get("insufficient_evidence", False),
                "notes": sec.get("notes", []),
            })
        if st.button("Save edits + learn patterns"):
            with st.spinner("Capturing edits and extracting patterns..."):
                try:
                    res = _api_post(
                        "/edits",
                        json={"draft_id": draft_for_edit["draft_id"],
                              "sections": edited_sections},
                    )
                    st.success(
                        f"Captured {res['edit_count']} edit ops; "
                        f"learned {res['patterns_learned']} pattern(s)."
                    )
                    st.json(res["patterns"])
                except Exception as e:
                    st.error(f"Failed: {e}")
        if st.button("Re-draft using learned patterns"):
            with st.spinner("Re-drafting..."):
                try:
                    res = _api_post(
                        "/redraft",
                        json={"case_id": draft_for_edit["draft"]["case_id"]},
                    )
                    st.session_state["redraft"] = res
                    st.success(f"New draft {res['draft_id']} created.")
                except Exception as e:
                    st.error(f"Failed: {e}")
        if st.session_state.get("redraft"):
            st.markdown("---")
            st.markdown("### Re-drafted output")
            for sec in st.session_state["redraft"]["draft"]["sections"]:
                st.markdown(f"#### {sec['name']}")
                for sent in sec.get("sentences", []):
                    tag = "✅" if sent.get("supported") else "⚠️"
                    st.write(f"{tag} {sent['text']}")


with tabs[4]:
    st.subheader("Learned patterns")
    section_filter = st.text_input(
        "section filter (optional)", value="", key="pat_filter",
    )
    min_support = st.number_input("min support", min_value=1, value=1)
    params = {"min_support": min_support}
    if section_filter:
        params["section"] = section_filter
    try:
        res = _api_get("/patterns", params=params)
        for p in res.get("patterns", []):
            with st.expander(
                f"[{p['section']}/{p['kind']}] support={p['support_count']}"
            ):
                st.write(f"**Rule:** {p['rule']}")
                if p.get("example_before"):
                    st.code(p["example_before"], language="text")
                if p.get("example_after"):
                    st.success(p["example_after"])
                st.caption(p.get("rationale") or "")
    except Exception as e:
        st.error(f"API unreachable: {e}")


with tabs[5]:
    st.markdown("""
**This app** ingests messy legal documents, retrieves evidence, drafts a
grounded case-fact summary, captures operator edits, extracts reusable
patterns, and uses them on the next draft.

Workflow: **Ingest → Draft → Edit → Save → Re-draft**.

Every sentence in the draft carries an inspectable citation. Unsupported
sentences are flagged rather than silently kept. Operator patterns persist
across cases.
""")
