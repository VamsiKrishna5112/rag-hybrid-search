from rag import DEMO_DOCS, HybridIndex, answer, chunk
def test_retrieves_remote_work():
    idx = HybridIndex(DEMO_DOCS)
    assert idx.search("work from home days")[0]["doc"] == "remote-work"
def test_retrieves_leave():
    idx = HybridIndex(DEMO_DOCS)
    assert idx.search("paid leave carry forward")[0]["doc"] == "leave-policy"
def test_answer_has_sources():
    idx = HybridIndex(DEMO_DOCS)
    r = answer(idx, "hotel limit per night")
    assert r["sources"] and r["sources"][0] == "expense-policy"
def test_chunking_overlap():
    assert len(chunk("word " * 200)) > 2
