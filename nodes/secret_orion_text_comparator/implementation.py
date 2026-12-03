# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
from nodes.secret_orion_text_to_image.implementation import re


class OrionTextComparator:
    """
    Comparateur de texte V9 (Visual Diff).
    """

    def compare(self, text_a, text_b, mode):
        ca, cb = text_a, text_b
        if mode == "Ignore Whitespaces":
            ca = re.sub(r'\s+', '', ca)
            cb = re.sub(r'\s+', '', cb)
        
        if ca == cb: return (f"✅ MATCH (Len: {len(ca)})", True)
        
        # Recherche première différence
        limit = min(len(ca), len(cb))
        diff_idx = -1
        for i in range(limit):
            if ca[i] != cb[i]:
                diff_idx = i
                break
        
        if diff_idx == -1:
            return (f"❌ LENGTH MISMATCH\nA: {len(ca)} chars\nB: {len(cb)} chars\n(Prefix matches)", False)
        
        # Contexte visuel (10 chars avant, 10 chars après)
        start = max(0, diff_idx - 10)
        end = min(limit, diff_idx + 10)
        
        ctx_a = ca[start:end].replace('\n', '↵')
        ctx_b = cb[start:end].replace('\n', '↵')
        pointer = " " * (diff_idx - start) + "^"
        
        report = f"❌ MISMATCH at index {diff_idx}\n"
        report += f"A: ...{ctx_a}...\n"
        report += f"B: ...{ctx_b}...\n"
        report += f"      {pointer} (Diff starts here)"
        
        return (report, False)
