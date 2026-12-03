# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.
import torch

# Stockage global
_ORION_GLOBAL_BUS = {}



class OrionSimpleTextNode:
    """
    Node 3 : Simple Text Pad.
    """


    def process_text(self, text_field, text_in=None):
        result = ""
        if text_in:
            result += text_in
            if text_field:
                result += "\n" + text_field
        else:
            result = text_field
        return (result,)
