import json
import os

target_path = "/Users/hiten/IU Coursework/AI Projects/llm-training/data/raw_pairs/batch_ext_pro_L5_05.jsonl"
os.makedirs(os.path.dirname(target_path), exist_ok=True)

pairs = []

# Helper lists for phrasing variations
artists_synonyms = ["artists", "music artists", "musicians", "bands and performers", "singers and groups"]
have_albums_synonyms = [
    "have albums with tracks in", 
    "have produced albums containing tracks from", 
    "released albums that feature tracks in", 
    "have albums spanning across",
    "have recorded albums with tracks belonging to"
]
genres_synonyms = ["different genres", "distinct genres", "unique genres", "genres of music", "separate genres"]

# Let's build 10 categories, each having exactly 20 pairs.

# ==================== CATEGORY 1: Basic Name Queries (20 pairs) ====================
# We vary N from 1 to 5, operators, and phrasing.
cat1_templates = [
    # N = 3, operator >
    ("Which {artists} {have_albums} more than 3 {genres}?", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    ("List the names of {artists} who {have_albums} more than three {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    ("Find the {artists} whose albums contain tracks in more than 3 {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    ("Show all {artists} that {have_albums} more than 3 {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    
    # N = 2, operator >
    ("Which {artists} {have_albums} more than 2 {genres}?", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2"),
    ("List the {artists} who {have_albums} more than two {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2"),
    
    # N = 3, operator >=
    ("Identify the {artists} who {have_albums} at least 3 {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3"),
    ("Which {artists} {have_albums} 3 or more {genres}?", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3"),
    
    # N = 4, operator >=
    ("List the {artists} who {have_albums} at least 4 {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 4"),
    ("Find {artists} who {have_albums} four or more {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 4"),

    # N = 1, operator >
    ("Which {artists} {have_albums} more than 1 {genres}?", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 1"),
    ("List the names of {artists} who {have_albums} multiple {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 1"),

    # N = 2, operator >=
    ("Find the {artists} whose albums contain tracks in at least 2 {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2"),
    ("Show the {artists} who {have_albums} 2 or more {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2"),

    # N = 3, operator =
    ("Which {artists} {have_albums} exactly 3 {genres}?", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) = 3"),
    ("List the {artists} who {have_albums} exactly three {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) = 3"),

    # N = 2, operator =
    ("Find the {artists} who {have_albums} exactly 2 {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) = 2"),
    ("Show {artists} who {have_albums} exactly two {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) = 2"),

    # N = 4, operator >
    ("Which {artists} {have_albums} more than 4 {genres}?", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 4"),
    ("List the {artists} who {have_albums} more than four {genres}.", 
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 4")
]

for idx, (q, s) in enumerate(cat1_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# ==================== CATEGORY 2: Name + Genre Count (20 pairs) ====================
cat2_templates = [
    # > 3
    ("List {artists} and the number of {genres} they cover, filtering for those with more than 3 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    ("Find the {artists} and their distinct genre counts, where the count is greater than 3.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS distinct_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    ("Show the name and number of {genres} for {artists} who {have_albums} more than three {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    
    # > 2
    ("List {artists} and the number of {genres} they cover, filtering for those with more than 2 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2"),
    ("Find the {artists} and their distinct genre counts, where the count is greater than 2.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS distinct_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2"),
    ("Show the name and number of {genres} for {artists} who {have_albums} more than two {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2"),

    # >= 3
    ("List {artists} alongside their genre counts, selecting only those with at least 3 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3"),
    ("Identify the {artists} and their genre count for anyone spanning 3 or more {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS distinct_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3"),

    # >= 4
    ("List {artists} alongside their genre counts, selecting only those with at least 4 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 4"),
    ("Identify the {artists} and their genre count for anyone spanning 4 or more {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS distinct_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 4"),

    # > 1
    ("Find the {artists} and their genre counts for those who {have_albums} more than 1 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 1"),
    ("List {artists} who {have_albums} multiple {genres}, along with their genre count.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 1"),

    # = 3
    ("List {artists} and their genre count for those with exactly 3 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) = 3"),
    ("Find the {artists} spanning exactly three {genres}, showing their names and the count.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS distinct_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) = 3"),

    # = 2
    ("List {artists} and their genre count for those with exactly 2 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) = 2"),
    ("Find the {artists} spanning exactly two {genres}, showing their names and the count.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS distinct_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) = 2"),

    # > 4
    ("List {artists} and their genre count for those with more than 4 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 4"),
    ("Show the name and number of {genres} for {artists} who {have_albums} more than four {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 4"),

    # >= 2
    ("Show {artists} and the count of their unique genres, if they {have_albums} at least 2 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2"),
    ("Retrieve the name and genre count of {artists} with 2 or more {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2")
]

for idx, (q, s) in enumerate(cat2_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# ==================== CATEGORY 3: Explicit Genre Joins (20 pairs) ====================
cat3_templates = [
    # > 3
    ("Which {artists} have albums with tracks belonging to more than 3 {genres} (joining genre table)?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),
    ("Find the names of {artists} who {have_albums} more than 3 unique {genres}, joining the genre table.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),
    
    # > 2
    ("Which {artists} have albums with tracks belonging to more than 2 {genres} (joining genre table)?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2"),
    ("Find the names of {artists} who {have_albums} more than 2 unique {genres}, joining the genre table.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2"),

    # >= 3
    ("List {artists} who {have_albums} at least 3 distinct {genres}, joining the genre table.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3"),
    ("Show {artists} with albums spanning 3 or more genres, resolving the genre names.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3"),

    # >= 4
    ("List {artists} who {have_albums} at least 4 distinct {genres}, joining the genre table.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 4"),
    ("Show {artists} with albums spanning 4 or more genres, resolving the genre names.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 4"),

    # > 1
    ("Find the {artists} who have tracks in more than 1 genre, joining the genre table.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 1"),

    # = 3
    ("Identify {artists} whose albums contain tracks in exactly 3 different genres.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) = 3"),

    # = 2
    ("Identify {artists} whose albums contain tracks in exactly 2 different genres.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) = 2"),

    # Show count as well with Genre join
    ("Retrieve the names of {artists} and the count of their unique genres, for those with more than 3 genres, joining the genre table.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS count_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),
    ("Show {artists} and their unique genre count if they cover more than 3 genres, resolved using the Genre table.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS distinct_genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),
    ("List the {artists} and their genre count for those with at least 3 unique genres, joining the genre table.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3"),
    
    # > 4
    ("Find the names of {artists} who {have_albums} more than 4 unique {genres}, joining the genre table.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 4"),
    ("Show {artists} and their unique genre count if they cover more than 4 genres, resolved using the Genre table.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS distinct_genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 4"),
    
    # >= 2
    ("List the {artists} and their genre count for those with at least 2 unique genres, joining the genre table.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 2"),
    ("Retrieve the names of {artists} and the count of their unique genres, for those with more than 2 genres, joining the genre table.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS count_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2"),
    
    # = 4
    ("Identify {artists} whose albums contain tracks in exactly 4 different genres.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) = 4"),
    ("Show {artists} and their unique genre count if they cover exactly 4 genres, resolved using the Genre table.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS distinct_genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) = 4")
]

for idx, (q, s) in enumerate(cat3_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# ==================== CATEGORY 4: Orderings and Sorting (20 pairs) ====================
cat4_templates = [
    # Name alphabetical
    ("List {artists} who {have_albums} more than 3 {genres}, sorted alphabetically by name.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 ORDER BY ar.Name"),
    ("Show the names of {artists} with tracks in at least 3 different genres, ordered alphabetically.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3 ORDER BY ar.Name"),
    
    # Name descending
    ("List {artists} who {have_albums} more than 3 {genres}, sorted in descending order of their name.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 ORDER BY ar.Name DESC"),
    ("Show the names of {artists} with tracks in at least 3 different genres, ordered by name descending.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3 ORDER BY ar.Name DESC"),

    # Genre Count ascending
    ("Find the {artists} spanning more than 3 {genres}, ordered by the number of genres in ascending order.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 ORDER BY genre_count ASC"),
    ("List {artists} with at least 3 genres, sorted by genre count ascending.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3 ORDER BY genre_count ASC"),

    # Genre Count descending
    ("Find the {artists} spanning more than 3 {genres}, ordered by the number of genres in descending order.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 ORDER BY genre_count DESC"),
    ("List {artists} with at least 3 genres, sorted by genre count descending.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3 ORDER BY genre_count DESC"),

    # > 2 threshold
    ("List {artists} with more than 2 genres, ordered alphabetically by name.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 ORDER BY ar.Name"),
    ("Find {artists} with more than 2 genres, sorted by the number of unique genres descending.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 ORDER BY genre_count DESC"),

    # >= 4 threshold
    ("List {artists} with at least 4 genres, ordered alphabetically.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 4 ORDER BY ar.Name"),
    ("Find {artists} with at least 4 genres, sorted by the number of unique genres descending.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 4 ORDER BY genre_count DESC"),

    # Joining Genre explicitly with order by
    ("List {artists} who {have_albums} more than 3 {genres}, ordered alphabetically by name (explicit genre join).",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3 ORDER BY ar.Name"),
    ("Find the {artists} spanning more than 3 {genres}, ordered by the number of genres descending (explicit genre join).",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3 ORDER BY genre_count DESC"),
    ("Show the names of {artists} with tracks in at least 3 different genres, ordered by name descending (explicit genre join).",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3 ORDER BY ar.Name DESC"),

    # > 2 threshold (explicit genre join)
    ("List {artists} with more than 2 genres, ordered alphabetically by name (explicit genre join).",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2 ORDER BY ar.Name"),
    ("Find {artists} with more than 2 genres, sorted by the number of unique genres descending (explicit genre join).",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2 ORDER BY genre_count DESC"),

    # >= 2 threshold (explicit genre join)
    ("List {artists} with at least 2 genres, ordered alphabetically (explicit genre join).",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 2 ORDER BY ar.Name"),
    ("Find {artists} with at least 2 genres, sorted by the number of unique genres descending (explicit genre join).",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 2 ORDER BY genre_count DESC"),
    ("Show the names of {artists} with tracks in at least 2 different genres, ordered by name descending (explicit genre join).",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 2 ORDER BY ar.Name DESC")
]

for idx, (q, s) in enumerate(cat4_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# ==================== CATEGORY 5: Name Filters on Artist (20 pairs) ====================
# Filters like NOT LIKE 'A%', LIKE 'M%', length of name, etc.
cat5_templates = [
    # > 3 genres
    ("Which {artists} whose names do not start with 'A' {have_albums} more than 3 {genres}?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 AND ar.Name NOT LIKE 'A%'"),
    ("List the names of {artists} not starting with 'T' who {have_albums} more than three {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 AND ar.Name NOT LIKE 'T%'"),
    ("Find the {artists} whose names start with 'M' and who {have_albums} more than 3 {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 AND ar.Name LIKE 'M%'"),
    ("Show all {artists} whose names start with 'S' that {have_albums} more than 3 {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 AND ar.Name LIKE 'S%'"),
    
    # > 2 genres
    ("Which {artists} whose names do not start with 'B' {have_albums} more than 2 {genres}?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 AND ar.Name NOT LIKE 'B%'"),
    ("List the {artists} not starting with 'P' who {have_albums} more than two {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 AND ar.Name NOT LIKE 'P%'"),
    ("Find the {artists} whose names start with 'L' and who {have_albums} more than 2 {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 AND ar.Name LIKE 'L%'"),
    
    # >= 3 genres
    ("Identify the {artists} whose names do not start with 'C' who {have_albums} at least 3 {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3 AND ar.Name NOT LIKE 'C%'"),
    ("Which {artists} with names starting with 'R' {have_albums} 3 or more {genres}?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3 AND ar.Name LIKE 'R%'"),
    ("List the {artists} not starting with 'D' who {have_albums} at least 3 {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3 AND ar.Name NOT LIKE 'D%'"),

    # >= 2 genres
    ("Find the {artists} whose names do not start with 'J' whose albums contain tracks in at least 2 {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2 AND ar.Name NOT LIKE 'J%'"),
    ("Show the {artists} with names starting with 'B' who {have_albums} 2 or more {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2 AND ar.Name LIKE 'B%'"),
    ("Which {artists} not starting with 'M' {have_albums} at least 2 {genres}?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2 AND ar.Name NOT LIKE 'M%'"),

    # Name contains specific substrings
    ("Find {artists} whose names contain 'Rock' and who {have_albums} more than 1 {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 1 AND ar.Name LIKE '%Rock%'"),
    ("List {artists} with 'The' in their names who {have_albums} at least 2 {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2 AND ar.Name LIKE '%The%'"),
    ("Retrieve the names of {artists} containing 'a' that {have_albums} more than 2 {genres}.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 AND ar.Name LIKE '%a%'"),

    # with genre counts and filter
    ("List {artists} not starting with 'G' and their unique genre counts, if they have more than 2 genres.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 AND ar.Name NOT LIKE 'G%'"),
    ("Show the names and genre counts of {artists} starting with 'A' that {have_albums} at least 2 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2 AND ar.Name LIKE 'A%'"),
    ("Identify the {artists} not starting with 'E' and their genre counts if they have exactly 3 genres.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS distinct_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) = 3 AND ar.Name NOT LIKE 'E%'"),
    ("Find the {artists} starting with 'S' and their genre count for those with more than 3 {genres}.",
     "SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 AND ar.Name LIKE 'S%'")
]

for idx, (q, s) in enumerate(cat5_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# ==================== CATEGORY 6: Genre Filter Queries (20 pairs) ====================
# e.g., excluding classical, excluding rock, etc.
# Since we need HAVING and WHERE together.
cat6_templates = [
    # Excluding 'Classical'
    ("Which {artists} {have_albums} more than 3 {genres}, excluding 'Classical' tracks?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Classical' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),
    ("List the names of {artists} whose albums contain tracks in more than 3 unique {genres}, excluding the 'Classical' genre.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Classical' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),

    # Excluding 'Rock'
    ("Find {artists} who {have_albums} more than 2 {genres}, not counting 'Rock' tracks.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Rock' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2"),
    ("Show all {artists} that {have_albums} at least 3 {genres}, when excluding 'Rock' tracks.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Rock' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3"),

    # Excluding 'Jazz'
    ("Identify the {artists} who {have_albums} more than 2 {genres}, excluding the 'Jazz' genre.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Jazz' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2"),
    ("Which {artists} {have_albums} at least 3 {genres}, not including 'Jazz' in the count?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Jazz' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3"),

    # Excluding 'Metal'
    ("List the {artists} whose albums cover more than 3 {genres}, omitting 'Metal' tracks.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Metal' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),
    ("Find {artists} who {have_albums} at least 2 {genres}, excluding 'Metal'.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Metal' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 2"),

    # Excluding 'Latin'
    ("Which {artists} {have_albums} more than 3 {genres}, ignoring 'Latin' tracks?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Latin' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),
    ("Show the {artists} who {have_albums} at least 3 {genres}, excluding the 'Latin' genre.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Latin' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3"),

    # Excluding 'Blues'
    ("Find the {artists} who {have_albums} more than 2 {genres}, excluding 'Blues'.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Blues' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2"),
    ("List {artists} with at least 3 {genres}, omitting 'Blues' tracks.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Blues' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3"),

    # Excluding multiple genres
    ("Which {artists} {have_albums} more than 2 {genres}, excluding both 'Classical' and 'Jazz' tracks?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name NOT IN ('Classical', 'Jazz') GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2"),
    ("Show all {artists} that {have_albums} more than 3 {genres}, when omitting 'Classical' and 'Metal' tracks.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name NOT IN ('Classical', 'Metal') GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),

    # With genre counts and exclusions
    ("List {artists} and their unique genre counts for those with more than 3 genres, excluding 'Soundtrack' tracks.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Soundtrack' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),
    ("Find the {artists} and their distinct genre counts, where the count is greater than 2, excluding 'Classical' tracks.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS distinct_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Classical' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2"),
    ("Show the name and number of {genres} for {artists} who {have_albums} at least 3 genres, excluding 'Rock' tracks.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Rock' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3"),
    ("List {artists} and their genre counts for those with more than 2 genres, excluding 'Pop' tracks, sorted alphabetically.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Pop' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2 ORDER BY ar.Name"),
    ("Identify the {artists} and their genre counts for anyone spanning 3 or more genres when excluding 'Reggae' tracks.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS distinct_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Reggae' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) >= 3"),
    ("Show the name and number of {genres} for {artists} who {have_albums} more than 3 genres, excluding 'Alternative' tracks, ordered by genre count descending.",
     "SELECT ar.Name, COUNT(DISTINCT g.GenreId) AS num_genres FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name <> 'Alternative' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3 ORDER BY num_genres DESC")
]

for idx, (q, s) in enumerate(cat6_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# ==================== CATEGORY 7: Customer Country Filters (20 pairs) ====================
# We combine Artist, Album, Track, InvoiceLine, Invoice, Customer.
countries = ['USA', 'Canada', 'Brazil', 'Germany', 'France', 'United Kingdom']
cat7_templates = []
for i, country in enumerate(countries):
    # threshold 3
    cat7_templates.append(
        (f"Which {{artists}} {{have_albums}} more than 3 {{genres}} purchased by customers in {country}?",
         f"SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.Country = '{country}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3")
    )
    cat7_templates.append(
        (f"List the {{artists}} who {{have_albums}} at least 3 {{genres}} purchased by customers residing in {country}.",
         f"SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.Country = '{country}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3")
    )
    # threshold 2
    cat7_templates.append(
        (f"Find the names of {{artists}} {{have_albums}} more than 2 {{genres}} purchased by customers in {country}.",
         f"SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.Country = '{country}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2")
    )

# Add 2 more to make exactly 20
cat7_templates.append(
    ("Which {artists} {have_albums} more than 3 {genres} purchased by customers in Portugal?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.Country = 'Portugal' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3")
)
cat7_templates.append(
    ("Find the names of {artists} {have_albums} more than 2 {genres} purchased by customers in India.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.Country = 'India' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2")
)

for idx, (q, s) in enumerate(cat7_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# ==================== CATEGORY 8: Customer City Filters (20 pairs) ====================
cities = ['Berlin', 'Paris', 'London', 'Prague', 'São Paulo']
cat8_templates = []
for i, city in enumerate(cities):
    # threshold 3
    cat8_templates.append(
        (f"Which {{artists}} {{have_albums}} more than 3 {{genres}} purchased by customers in the city of {city}?",
         f"SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.City = '{city}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3")
    )
    # threshold 2
    cat8_templates.append(
        (f"List the {{artists}} who {{have_albums}} more than 2 {{genres}} purchased by customers in {city}.",
         f"SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.City = '{city}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2")
    )
    # threshold 2 and show counts
    cat8_templates.append(
        (f"Find the names and genre counts of {{artists}} who {{have_albums}} at least 2 {{genres}} purchased by customers in {city}.",
         f"SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.City = '{city}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2")
    )
    # threshold 3 and show counts
    cat8_templates.append(
        (f"Show the names and genre counts of {{artists}} who {{have_albums}} at least 3 {{genres}} purchased by customers in {city}.",
         f"SELECT ar.Name, COUNT(DISTINCT t.GenreId) AS genre_count FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.City = '{city}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3")
    )

for idx, (q, s) in enumerate(cat8_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# ==================== CATEGORY 9: Sales Year Filters (20 pairs) ====================
years = ['2009', '2010', '2011', '2012', '2013']
cat9_templates = []
for i, year in enumerate(years):
    # threshold 3
    cat9_templates.append(
        (f"Which {{artists}} {{have_albums}} more than 3 {{genres}} purchased in {year}?",
         f"SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId WHERE strftime('%Y', i.InvoiceDate) = '{year}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3")
    )
    # threshold 2
    cat9_templates.append(
        (f"List the {{artists}} who {{have_albums}} more than 2 {{genres}} purchased in the year {year}.",
         f"SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId WHERE strftime('%Y', i.InvoiceDate) = '{year}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2")
    )
    # threshold 2, sorted
    cat9_templates.append(
        (f"Find the names of {{artists}} who {{have_albums}} more than 2 {{genres}} purchased in {year}, sorted alphabetically.",
         f"SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId WHERE strftime('%Y', i.InvoiceDate) = '{year}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 ORDER BY ar.Name")
    )
    # threshold 3, sorted
    cat9_templates.append(
        (f"Show {{artists}} who {{have_albums}} at least 3 {{genres}} purchased in {year}, ordered alphabetically.",
         f"SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId WHERE strftime('%Y', i.InvoiceDate) = '{year}' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3 ORDER BY ar.Name")
    )

for idx, (q, s) in enumerate(cat9_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# ==================== CATEGORY 10: Advanced Combined & Media Types & Playlists (20 pairs) ====================
cat10_templates = [
    # MPEG audio file filters
    ("Which {artists} {have_albums} more than 3 {genres} in MPEG audio format?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId WHERE mt.Name = 'MPEG audio file' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    ("List the {artists} who {have_albums} more than 2 {genres} of MPEG audio tracks.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId WHERE mt.Name = 'MPEG audio file' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2"),
    ("Find the names of {artists} {have_albums} at least 3 {genres} in MPEG format.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId WHERE mt.Name = 'MPEG audio file' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3"),

    # Protected AAC audio file filters
    ("Which {artists} {have_albums} more than 2 {genres} in Protected AAC format?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId WHERE mt.Name = 'Protected AAC audio file' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2"),
    ("List the names of {artists} with at least 2 {genres} of Protected AAC audio tracks.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId WHERE mt.Name = 'Protected AAC audio file' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2"),

    # Playlist filters
    ("Which {artists} {have_albums} more than 3 {genres} included in the playlist 'Music'?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN PlaylistTrack pt ON t.TrackId = pt.TrackId JOIN Playlist p ON pt.PlaylistId = p.PlaylistId WHERE p.Name = 'Music' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    ("List the {artists} who {have_albums} more than 2 {genres} included in the '90s Music' playlist.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN PlaylistTrack pt ON t.TrackId = pt.TrackId JOIN Playlist p ON pt.PlaylistId = p.PlaylistId WHERE p.Name = '90s Music' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2"),
    ("Find {artists} who {have_albums} at least 3 {genres} that are featured in the playlist 'Music'.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN PlaylistTrack pt ON t.TrackId = pt.TrackId JOIN Playlist p ON pt.PlaylistId = p.PlaylistId WHERE p.Name = 'Music' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3"),
    ("Show the names of {artists} who {have_albums} at least 2 {genres} in the 'TV Shows' playlist.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN PlaylistTrack pt ON t.TrackId = pt.TrackId JOIN Playlist p ON pt.PlaylistId = p.PlaylistId WHERE p.Name = 'TV Shows' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 2"),

    # Advanced Combined Sales + Exclusions
    ("Which {artists} {have_albums} more than 3 {genres} purchased by USA customers, excluding 'Rock'?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.Country = 'USA' AND g.Name <> 'Rock' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 3"),
    ("List {artists} with more than 2 {genres} purchased in Canada, excluding 'Metal' tracks.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN Genre g ON t.GenreId = g.GenreId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.Country = 'Canada' AND g.Name <> 'Metal' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT g.GenreId) > 2"),
    ("Find the names of {artists} {have_albums} at least 3 {genres} purchased in 2012 by USA customers.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.Country = 'USA' AND strftime('%Y', i.InvoiceDate) = '2012' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3"),
    ("Show {artists} with more than 3 {genres} purchased in 2010 by Canadian customers.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.Country = 'Canada' AND strftime('%Y', i.InvoiceDate) = '2010' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    
    # Custom aggregations inside HAVING + filters
    ("List the {artists} who {have_albums} more than 3 {genres} and have a name starting with 'V'.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 AND ar.Name LIKE 'V%'"),
    ("Find the {artists} starting with 'J' who {have_albums} more than 2 {genres} in the 'Music' playlist.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN PlaylistTrack pt ON t.TrackId = pt.TrackId JOIN Playlist p ON pt.PlaylistId = p.PlaylistId WHERE p.Name = 'Music' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 AND ar.Name LIKE 'J%'"),
    ("Show {artists} with names containing 'o' who {have_albums} more than 3 {genres} purchased in 2011.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId WHERE strftime('%Y', i.InvoiceDate) = '2011' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3 AND ar.Name LIKE '%o%'"),
    ("Retrieve {artists} with names containing 'e' who {have_albums} more than 2 {genres} purchased in 2012.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId WHERE strftime('%Y', i.InvoiceDate) = '2012' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2 AND ar.Name LIKE '%e%'"),
    ("Which {artists} {have_albums} more than 3 {genres} that have been bought in Berlin?",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.City = 'Berlin' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 3"),
    ("List the {artists} who {have_albums} more than 2 {genres} purchased by customers in London.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE c.City = 'London' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) > 2"),
    ("Find the names of {artists} with at least 3 {genres} of MPEG audio tracks purchased in USA.",
     "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId JOIN Track t ON al.AlbumId = t.AlbumId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId JOIN InvoiceLine il ON t.TrackId = il.TrackId JOIN Invoice i ON il.InvoiceId = i.InvoiceId JOIN Customer c ON i.CustomerId = c.CustomerId WHERE mt.Name = 'MPEG audio file' AND c.Country = 'USA' GROUP BY ar.ArtistId, ar.Name HAVING COUNT(DISTINCT t.GenreId) >= 3")
]

for idx, (q, s) in enumerate(cat10_templates):
    art = artists_synonyms[idx % len(artists_synonyms)]
    alb = have_albums_synonyms[(idx + 1) % len(have_albums_synonyms)]
    gen = genres_synonyms[(idx + 2) % len(genres_synonyms)]
    pairs.append({
        "question": q.format(artists=art, have_albums=alb, genres=gen),
        "sql": s,
        "bucket": "L5"
    })

# Check that the number of pairs is exactly 200
print(f"Constructed {len(pairs)} pairs")
assert len(pairs) == 200, f"Expected 200 pairs, got {len(pairs)}"

# Verify uniqueness
questions = [p["question"] for p in pairs]
unique_questions = set(questions)
print(f"Unique questions count: {len(unique_questions)}")
assert len(questions) == len(unique_questions), "Duplicate questions found!"

# Write out the JSONL file
with open(target_path, "w") as f:
    for pair in pairs:
        f.write(json.dumps(pair) + "\n")

print("Successfully wrote exactly 200 pairs to standard path.")
