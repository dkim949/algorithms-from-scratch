import unittest

from llm.agents_and_tools.rag_drills import (
    DOCUMENTS, cosine, dense, graph_evidence, lexical, reciprocal_rank,
    retrieve_or_abstain, rrf, split_headings,
)


class RagDrillsTests(unittest.TestCase):
    def test_chunking(self):
        chunks = split_headings(DOCUMENTS)
        self.assertEqual([x.id for x in chunks], ["c1", "c2", "c3"])
        self.assertIn("### Return", chunks[0].text)
        self.assertEqual(split_headings(""), [])

    def test_preamble_and_matching_fence(self):
        text = "Preamble\n## A\n~~~md\n## not A\n~~~\n## B\nY"
        self.assertEqual([x.title for x in split_headings(text)], ["Preamble", "A", "B"])
        self.assertIn("## not A", split_headings(text)[1].text)
        marker = chr(96)
        text = f"## A\n{marker * 4}py\n{marker * 3}\n## still A\n{marker * 4}\n## B"
        self.assertEqual([c.title for c in split_headings(text)], ["A", "B"])

    def test_evidence_and_abstention(self):
        chunks = split_headings(DOCUMENTS)
        self.assertEqual(retrieve_or_abstain("camera loans", chunks)["evidence_ids"], ["c1"])
        self.assertEqual(retrieve_or_abstain("camera", chunks)["status"], "abstain")
        self.assertEqual(lexical("orbital probe", chunks), [])
        with self.assertRaises(ValueError):
            retrieve_or_abstain("camera", chunks, 0)

    def test_cosine(self):
        self.assertAlmostEqual(cosine((1, 0), (3, 0)), 1.0)
        self.assertAlmostEqual(cosine((1, 0), (0, 3)), 0.0)
        self.assertAlmostEqual(cosine((1, 0), (-3, 0)), -1.0)
        for vector in ((0, 0), (1,), (float("nan"), 1), ()):
            with self.assertRaises(ValueError):
                cosine((1, 0), vector)
        self.assertEqual(dense((1, 0), {"b": (1, 0), "a": (2, 0)})[0][0], "a")

    def test_fusion_and_rank(self):
        self.assertEqual(rrf([["a", "a", "b"], ["b"]], k=10)[0][0], "b")
        self.assertEqual(rrf([], k=10), [])
        self.assertEqual(reciprocal_rank(["a", "b"], "b"), 0.5)
        self.assertEqual(reciprocal_rank(["a"], "c"), 0.0)

    def test_graph_scope(self):
        self.assertEqual(graph_evidence(["library"], [], "local"), ["c1", "c3"])
        self.assertEqual(graph_evidence([], ["astronomy"], "global"), ["c2"])
        self.assertEqual(graph_evidence(["camera"], ["loan desk"], "hybrid"), ["c1"])
        self.assertEqual(graph_evidence([], [], "hybrid"), [])
        with self.assertRaises(ValueError):
            graph_evidence([], [], "unknown")
