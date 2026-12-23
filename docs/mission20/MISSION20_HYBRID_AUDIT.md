# Mission 20 — Hybrid Audit

## Flagship & Tests A–E Results (Real Local DB + Uploaded Docs, Zero Ollama)

- **Test A:** `HYBRID` (exp `HYBRID`) | `BOTH_EXECUTED` | doc=`5` db=`1` sql=`True` | `1221.46 ms` | verdict=`SUPPORTED`
- **Test B:** `DOCUMENT` (exp `DOCUMENT`) | `DOCUMENT_ONLY_EXECUTED` | doc=`4` db=`0` sql=`False` | `26.37 ms` | verdict=`SUPPORTED`
- **Test C:** `HYBRID` (exp `HYBRID`) | `BOTH_EXECUTED` | doc=`4` db=`1` sql=`True` | `45.76 ms` | verdict=`SUPPORTED`
- **Test D:** `HYBRID` (exp `HYBRID`) | `BOTH_EXECUTED` | doc=`3` db=`1` sql=`True` | `37.97 ms` | verdict=`SUPPORTED`
- **Test E:** `HYBRID` (exp `HYBRID`) | `BOTH_EXECUTED` | doc=`4` db=`1` sql=`True` | `41.11 ms` | verdict=`SUPPORTED`
- **Flagship:** `HYBRID` (exp `HYBRID`) | `BOTH_EXECUTED` | doc=`5` db=`1` sql=`True` | `32.92 ms` | verdict=`SUPPORTED`

## Streamlit AppTest Flagship Verification

```json
{
  "tabs": [
    "Hybrid Intelligence",
    "Document Intelligence",
    "Database Intelligence",
    "Answer Evidence",
    "AWS Service Status",
    "Verification Dashboard"
  ],
  "exceptions": [],
  "errors": [],
  "flagship_both_executed": true,
  "flagship_has_t3_micro": true,
  "flagship_has_price_00104": true,
  "has_nexacore_domain": true
}
```
