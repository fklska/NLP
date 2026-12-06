from __future__ import annotations

import unittest

from src.utils.ingest import html_to_md


class IngestTests(unittest.TestCase):
    def test_html_preserves_anchor_and_sql(self):
        html = """
        <html><head><title>Test</title></head><body><div id="docContent">
        <div class="sect1" id="INDEXES-TEST"><h2>11.1 Test</h2>
        <p>Text</p><pre class="programlisting">SELECT 1;</pre></div>
        </div></body></html>
        """
        markdown = html_to_md(html, "https://example.test/page")
        self.assertIn("## 11.1 Test {#INDEXES-TEST}", markdown)
        self.assertIn("```sql\nSELECT 1;\n```", markdown)

    def test_self_link_supplies_anchor_without_visible_hash(self):
        html = """
        <div id="docContent"><h2>Section<a class="self_link" href="#SECTION-ID">#</a></h2></div>
        """
        markdown = html_to_md(html)
        self.assertIn("## Section {#SECTION-ID}", markdown)
        self.assertNotIn("Section # {", markdown)


if __name__ == "__main__":
    unittest.main()
