# Adapted from Orion4D Secret Agent (MIT). See nodes/SECRET_AGENT_LICENSE.txt.


class DecodeDecimal:
    
    def decode(self, decimal_str):
        try:
            # Nettoyage et conversion
            # On accepte espaces, virgules ou sauts de ligne comme séparateurs
            clean_str = decimal_str.replace(",", " ").replace("\n", " ")
            parts = clean_str.split()
            
            decoded = "".join(chr(int(p)) for p in parts if p.strip().isdigit())
            return (decoded,)
        except Exception as e:
            return (f"Erreur Decimal: {str(e)}",)
