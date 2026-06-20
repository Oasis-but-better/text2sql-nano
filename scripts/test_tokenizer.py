"""
Round-trip test for src/tokenizer.py.
Trains on tokenizer_corpus_sample.txt, then verifies decode(encode(s)) == s
for all corpus lines PLUS tricky cases including embedded newlines.
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tokenizer import train_tokenizer, load_tokenizer

CORPUS = "/Users/hiten/IU Coursework/AI Projects/llm-training/data/tokenizer_corpus_sample.txt"
OUT = "/Users/hiten/IU Coursework/AI Projects/llm-training/data/tokenizer.json"

# Train
print("Training tokenizer...")
train_tokenizer([CORPUS], vocab_size=3000, out_path=OUT)

# Load from file (confirms decoder survives serialization)
tok = load_tokenizer(OUT)

# Print special token ids
print(f"\nSpecial token ids:")
print(f"  <PAD> = {tok.pad_id}")
print(f"  <BOS> = {tok.bos_id}")
print(f"  <SEP> = {tok.sep_id}")
print(f"  <EOS> = {tok.eos_id}")
print(f"  vocab_size = {tok.vocab_size}")

# Build test cases: all corpus lines + explicit tricky cases
with open(CORPUS) as f:
    corpus_lines = [line.rstrip("\n") for line in f if line.strip()]

# Tricky cases explicitly required by spec
tricky = [
    "SELECT * FROM Track\nWHERE Name = 'Rock'",         # embedded newline
    "WHERE Name = 'Rock'",                               # quoted string literal
    "WHERE UnitPrice = 0.99",                           # decimal
    "SELECT TrackId , Name , UnitPrice FROM Track",      # spaces around commas
    "WHERE BillingCountry = 'USA'",                      # spaces around =
    (
        "SELECT Track.Name , Album.Title , Artist.Name\n"
        "FROM Track\n"
        "JOIN Album ON Track.AlbumId = Album.AlbumId\n"
        "JOIN Artist ON Album.ArtistId = Artist.ArtistId\n"
        "WHERE Track.UnitPrice = 0.99"
    ),  # multi-JOIN with embedded newlines
    "SELECT Employee.FirstName , Employee.ReportsTo FROM Employee WHERE ReportsTo IS NULL",
    "WHERE InvoiceLine.UnitPrice = 0.99 AND Quantity = 2",
]

all_cases = corpus_lines + tricky

passed = 0
failed = 0
failures = []

for s in all_cases:
    ids = tok.encode(s)
    recovered = tok.decode(ids)
    if recovered == s:
        passed += 1
    else:
        failed += 1
        failures.append((s, recovered))

print(f"\nRound-trip results: {passed} passed, {failed} failed out of {len(all_cases)} cases")

if failures:
    print("\nFailed cases:")
    for orig, got in failures:
        print(f"  ORIG: {repr(orig)}")
        print(f"  GOT:  {repr(got)}")
        print()
else:
    print("All cases passed — lossless round-trip confirmed.")

# Test encode_pair
print("\nencode_pair smoke test:")
q = "What tracks cost 0.99?"
sql = "SELECT Name FROM Track WHERE UnitPrice = 0.99"
result = tok.encode_pair(q, sql)
ids = result["input_ids"]
mask = result["loss_mask"]
assert len(ids) == len(mask), "Length mismatch!"
assert ids[0] == tok.bos_id, "First token must be BOS"
assert ids[-1] == tok.eos_id, "Last token must be EOS"
assert mask[0] == 0, "BOS must have mask=0"
assert mask[-1] == 1, "EOS must have mask=1"
sep_pos = ids.index(tok.sep_id)
assert all(m == 0 for m in mask[:sep_pos + 1]), "Question span must have mask=0"
assert all(m == 1 for m in mask[sep_pos + 1:]), "SQL span must have mask=1"
print(f"  input_ids length: {len(ids)}")
print(f"  loss_mask sum (sql+eos tokens): {sum(mask)}")
print(f"  encode_pair: PASSED all assertions")
