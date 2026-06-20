import json
import sqlite3
import os

def main():
    db_path = '/Users/hiten/IU Coursework/AI Projects/llm-training/data/chinook.sqlite'
    output_path = '/Users/hiten/IU Coursework/AI Projects/llm-training/data/raw_pairs/batch_ext_pro_L5_13.jsonl'
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    pairs = []
    
    # -------------------------------------------------------------
    # 1. Basic / Sorting Queries (30 items)
    # -------------------------------------------------------------
    basic_templates = [
        # (question, sql)
        (
            "Find the name of each playlist that contains more tracks than the average playlist size.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "Show the names of playlists that contain more tracks than the average playlist size, sorted alphabetically.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name"
        ),
        (
            "List the playlists that have more tracks than the average size, ordered by name in reverse alphabetical order.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name DESC"
        ),
        (
            "Which playlists have more tracks than the average playlist size? Return their names and track counts.",
            "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "Find the playlists with more tracks than average and display their names and total track counts, ordered by track count descending.",
            "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY TrackCount DESC"
        ),
        (
            "Show the names and number of tracks for playlists that are larger than the average playlist size, sorted by track count ascending.",
            "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY TrackCount ASC"
        ),
        (
            "Which playlists contain a number of tracks that is greater than the average playlist size? List the name and count.",
            "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "List the names and track counts of playlists that contain more tracks than the average playlist size, sorted first by track count descending and then by name alphabetically.",
            "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY TrackCount DESC, p.Name ASC"
        ),
        (
            "Find playlists having more tracks than the average playlist size, and show the playlist names and track counts, ordered by name.",
            "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name"
        ),
        (
            "List the playlists with more tracks than the average playlist size, sorted by name.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name"
        ),
        (
            "Which playlists contain more tracks than the average number of tracks per playlist?",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT COUNT(*) * 1.0 / COUNT(DISTINCT PlaylistId) FROM PlaylistTrack)"
        ),
        (
            "Show the names and track counts of playlists having more tracks than the average track count across all playlists.",
            "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT COUNT(*) * 1.0 / COUNT(DISTINCT PlaylistId) FROM PlaylistTrack)"
        ),
        (
            "Find the playlists with more tracks than the average size of a playlist, and display their names, ordered by name.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT COUNT(*) * 1.0 / COUNT(DISTINCT PlaylistId) FROM PlaylistTrack) ORDER BY p.Name"
        ),
        (
            "Which playlists containing 'Music' in their name have more tracks than the average playlist size?",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId WHERE p.Name LIKE '%Music%' GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "Find the names and track counts of playlists that contain the word 'Music' and are larger than the average playlist size.",
            "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId WHERE p.Name LIKE '%Music%' GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "Which playlists with more tracks than average have names starting with the letter 'M'?",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId WHERE p.Name LIKE 'M%' GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "Show playlists that have more tracks than the average size and do not contain 'Video' in their name.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId WHERE p.Name NOT LIKE '%Video%' GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "Which playlists containing more tracks than the average playlist size do not contain 'Classical' in their title?",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId WHERE p.Name NOT LIKE '%Classical%' GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "Find the name and track count of playlists with more tracks than average that contain 'Music' and are sorted by track count.",
            "SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId WHERE p.Name LIKE '%Music%' GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY TrackCount"
        ),
        (
            "List the names of playlists that contain more tracks than average and have names ending with 'Music'.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId WHERE p.Name LIKE '%Music' GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "Which playlists contain more tracks than the average size of a playlist? Return the playlist name, ordered by name descending.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name DESC"
        ),
        (
            "Find all playlists that have a track count higher than average, and show their name.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "List the names of playlists that are larger than the average playlist, sorted in reverse alphabetical order.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name DESC"
        ),
        (
            "Which playlists have more tracks than the average playlist size, ordered by track count?",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY COUNT(pt.TrackId)"
        ),
        (
            "Find the playlists with more tracks than average and display their names, sorted by name ascending.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name ASC"
        ),
        (
            "Show the names of playlists that have more tracks than average, sorted alphabetically.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name"
        ),
        (
            "Which playlists have more tracks than average? List the names in alphabetical order.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name"
        ),
        (
            "List the names of all playlists with a track count greater than average.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        ),
        (
            "Show the names of playlists with a track count above average, ordered by name.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)) ORDER BY p.Name"
        ),
        (
            "Which playlists have more tracks than the average size? Return the name.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId GROUP BY p.PlaylistId, p.Name HAVING COUNT(pt.TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))"
        )
    ]
    
    for q, s in basic_templates:
        pairs.append({"question": q, "sql": s, "bucket": "L5"})
        
    # -------------------------------------------------------------
    # 2. Genre-based Queries (40 items)
    # -------------------------------------------------------------
    genres = ['Rock', 'Metal', 'Rock And Roll', 'Alternative & Punk', 'Latin', 'Reggae', 'Jazz', 'Blues', 'R&B/Soul', 'Electronica/Dance']
    
    # We will generate 4 queries per genre
    for genre in genres:
        q1 = f"Which playlists containing more tracks than the average playlist size contain {genre} tracks?"
        s1 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name = '{genre}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q2 = f"Show the names of playlists that have more tracks than average and include at least one track with the genre '{genre}'."
        s2 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name = '{genre}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q3 = f"Find playlists with more tracks than the average size that contain '{genre}' tracks, showing their name and track count."
        s3 = f"SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name = '{genre}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q4 = f"Which playlists with a size greater than the average playlist track count contain '{genre}' music, sorted by name?"
        s4 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name = '{genre}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name ORDER BY p.Name"
        
        pairs.extend([
            {"question": q1, "sql": s1, "bucket": "L5"},
            {"question": q2, "sql": s2, "bucket": "L5"},
            {"question": q3, "sql": s3, "bucket": "L5"},
            {"question": q4, "sql": s4, "bucket": "L5"}
        ])

    # -------------------------------------------------------------
    # 3. Artist-based Queries (32 items)
    # -------------------------------------------------------------
    artists = ['Accept', 'Aerosmith', 'Alanis Morissette', 'Alice In Chains', 'Led Zeppelin', 'Metallica', 'Queen', 'Kiss']
    for artist in artists:
        q1 = f"Which playlists containing more tracks than the average playlist size contain songs by '{artist}'?"
        s1 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId JOIN Artist ar ON al.ArtistId = ar.ArtistId WHERE ar.Name = '{artist}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q2 = f"Show the names of playlists that have more tracks than average and include at least one track by the artist '{artist}'."
        s2 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId JOIN Artist ar ON al.ArtistId = ar.ArtistId WHERE ar.Name = '{artist}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q3 = f"Find playlists with more tracks than the average size that contain '{artist}' songs, showing their name and track count."
        s3 = f"SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId JOIN Artist ar ON al.ArtistId = ar.ArtistId WHERE ar.Name = '{artist}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q4 = f"Which playlists with a size greater than the average playlist track count contain music by '{artist}', sorted by name?"
        s4 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId JOIN Artist ar ON al.ArtistId = ar.ArtistId WHERE ar.Name = '{artist}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name ORDER BY p.Name"
        
        pairs.extend([
            {"question": q1, "sql": s1, "bucket": "L5"},
            {"question": q2, "sql": s2, "bucket": "L5"},
            {"question": q3, "sql": s3, "bucket": "L5"},
            {"question": q4, "sql": s4, "bucket": "L5"}
        ])

    # -------------------------------------------------------------
    # 4. Album-based Queries (32 items)
    # -------------------------------------------------------------
    albums = ['Restless and Wild', 'Big Ones', 'Jagged Little Pill', 'Facelift', 'Prenda Minha', 'Greatest Hits II', 'Garage Inc. (Disc 1)', 'BBC Sessions [Disc 1] [Live]']
    for album in albums:
        q1 = f"Which playlists containing more tracks than the average playlist size contain tracks from the album '{album}'?"
        s1 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId WHERE al.Title = '{album}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q2 = f"Show the names of playlists that have more tracks than average and include at least one track from the album '{album}'."
        s2 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId WHERE al.Title = '{album}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q3 = f"Find playlists with more tracks than the average size that contain tracks from the album '{album}', showing their name and track count."
        s3 = f"SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId WHERE al.Title = '{album}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q4 = f"Which playlists with a size greater than the average playlist track count contain tracks from the album '{album}', sorted by name?"
        s4 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId WHERE al.Title = '{album}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name ORDER BY p.Name"
        
        pairs.extend([
            {"question": q1, "sql": s1, "bucket": "L5"},
            {"question": q2, "sql": s2, "bucket": "L5"},
            {"question": q3, "sql": s3, "bucket": "L5"},
            {"question": q4, "sql": s4, "bucket": "L5"}
        ])

    # -------------------------------------------------------------
    # 5. Composer-based Queries (20 items)
    # -------------------------------------------------------------
    composers = [
        'Alanis Morissette & Glenn Ballard', 
        'Steven Tyler, Joe Perry', 
        'Steven Tyler, Jim Vallance', 
        'Steven Tyler, Desmond Child', 
        'Steven Tyler, Richie Supa'
    ]
    for composer in composers:
        q1 = f"Which playlists containing more tracks than the average playlist size contain tracks composed by '{composer}'?"
        s1 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE t.Composer = '{composer}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q2 = f"Show the names of playlists that have more tracks than average and include at least one track composed by '{composer}'."
        s2 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE t.Composer = '{composer}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q3 = f"Find playlists with more tracks than the average size that contain tracks composed by '{composer}', showing their name and track count."
        s3 = f"SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE t.Composer = '{composer}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q4 = f"Which playlists with a size greater than the average playlist track count contain tracks composed by '{composer}', sorted by name?"
        s4 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE t.Composer = '{composer}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name ORDER BY p.Name"
        
        pairs.extend([
            {"question": q1, "sql": s1, "bucket": "L5"},
            {"question": q2, "sql": s2, "bucket": "L5"},
            {"question": q3, "sql": s3, "bucket": "L5"},
            {"question": q4, "sql": s4, "bucket": "L5"}
        ])

    # -------------------------------------------------------------
    # 6. MediaType-based Queries (16 items)
    # -------------------------------------------------------------
    media_types = ['MPEG audio file', 'Protected AAC audio file', 'AAC audio file', 'Purchased AAC audio file']
    for media_type in media_types:
        q1 = f"Which playlists containing more tracks than the average playlist size contain '{media_type}' tracks?"
        s1 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId WHERE mt.Name = '{media_type}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q2 = f"Show the names of playlists that have more tracks than average and include at least one track with the media type '{media_type}'."
        s2 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId WHERE mt.Name = '{media_type}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q3 = f"Find playlists with more tracks than the average size that contain '{media_type}' tracks, showing their name and track count."
        s3 = f"SELECT p.Name, COUNT(pt.TrackId) AS TrackCount FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId WHERE mt.Name = '{media_type}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        
        q4 = f"Which playlists with a size greater than the average playlist track count contain tracks of type '{media_type}', sorted by name?"
        s4 = f"SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN MediaType mt ON t.MediaTypeId = mt.MediaTypeId WHERE mt.Name = '{media_type}' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name ORDER BY p.Name"
        
        pairs.extend([
            {"question": q1, "sql": s1, "bucket": "L5"},
            {"question": q2, "sql": s2, "bucket": "L5"},
            {"question": q3, "sql": s3, "bucket": "L5"},
            {"question": q4, "sql": s4, "bucket": "L5"}
        ])

    # -------------------------------------------------------------
    # 7. Aggregate / Complex Metric Queries (30 items)
    # -------------------------------------------------------------
    aggregate_templates = [
        (
            "Find the total duration in milliseconds of playlists that contain more tracks than the average playlist size.",
            "SELECT SUM(t.Milliseconds) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "Calculate the total size in bytes of playlists that contain more tracks than the average playlist size.",
            "SELECT SUM(t.Bytes) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "Show the names and total duration in milliseconds for playlists with more tracks than average.",
            "SELECT p.Name, SUM(t.Milliseconds) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "What is the average track duration in milliseconds for playlists that are larger than average?",
            "SELECT AVG(t.Milliseconds) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "Find the total price of all tracks in playlists that contain more tracks than the average playlist size.",
            "SELECT SUM(t.UnitPrice) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "What is the average size in bytes of tracks in playlists that contain more tracks than the average playlist size?",
            "SELECT AVG(t.Bytes) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "Show the playlist name and the maximum track duration in milliseconds for playlists with more tracks than average.",
            "SELECT p.Name, MAX(t.Milliseconds) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Show the playlist name and the minimum track duration in milliseconds for playlists with more tracks than average.",
            "SELECT p.Name, MIN(t.Milliseconds) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "What is the maximum size in bytes of a track in playlists that are larger than the average playlist size?",
            "SELECT MAX(t.Bytes) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "What is the minimum size in bytes of a track in playlists containing more tracks than the average playlist size?",
            "SELECT MIN(t.Bytes) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "Find the average unit price of tracks in playlists that contain more tracks than the average playlist size.",
            "SELECT AVG(t.UnitPrice) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "Show the name and total price of all tracks for playlists that are larger than average.",
            "SELECT p.Name, SUM(t.UnitPrice) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Find the total duration in minutes of playlists that contain more tracks than the average playlist size.",
            "SELECT SUM(t.Milliseconds) / 60000.0 FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "Calculate the total size in megabytes of playlists that contain more tracks than the average playlist size.",
            "SELECT SUM(t.Bytes) / 1048576.0 FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "What is the average track duration in minutes for playlists that are larger than average?",
            "SELECT AVG(t.Milliseconds) / 60000.0 FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "Show the playlist name and the maximum track size in bytes for playlists with more tracks than average.",
            "SELECT p.Name, MAX(t.Bytes) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Show the playlist name and the minimum track size in bytes for playlists with more tracks than average.",
            "SELECT p.Name, MIN(t.Bytes) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Show the playlist name and the average track duration in milliseconds for playlists with more tracks than average.",
            "SELECT p.Name, AVG(t.Milliseconds) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Show the playlist name and the average track size in bytes for playlists with more tracks than average.",
            "SELECT p.Name, AVG(t.Bytes) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Find the total revenue in dollars of the tracks in playlists that contain more tracks than the average playlist size.",
            "SELECT SUM(il.UnitPrice * il.Quantity) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN InvoiceLine il ON t.TrackId = il.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "Calculate the total sales of tracks in playlists that have a size greater than the average playlist size.",
            "SELECT SUM(il.UnitPrice * il.Quantity) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN InvoiceLine il ON t.TrackId = il.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId)))"
        ),
        (
            "List the playlist names and the total revenue of tracks in playlists that contain more tracks than the average playlist size.",
            "SELECT p.Name, SUM(il.UnitPrice * il.Quantity) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN InvoiceLine il ON t.TrackId = il.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Show the name and number of unique albums represented in playlists that contain more tracks than the average playlist size.",
            "SELECT p.Name, COUNT(DISTINCT t.AlbumId) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Which playlists containing more tracks than average have tracks from more than 100 different albums? Return their names.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name HAVING COUNT(DISTINCT t.AlbumId) > 100"
        ),
        (
            "Show the names of playlists that contain more tracks than average and have tracks from more than 10 different genres.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name HAVING COUNT(DISTINCT t.GenreId) > 10"
        ),
        (
            "List the names and number of tracks for playlists that contain more tracks than average and have tracks from the genre 'Rock'.",
            "SELECT p.Name, COUNT(pt.TrackId) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name = 'Rock' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "List the names and number of tracks for playlists that contain more tracks than average and have tracks from the genre 'Metal'.",
            "SELECT p.Name, COUNT(pt.TrackId) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Genre g ON t.GenreId = g.GenreId WHERE g.Name = 'Metal' AND p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Show the names and number of unique genres in playlists that contain more tracks than the average playlist size.",
            "SELECT p.Name, COUNT(DISTINCT t.GenreId) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Show the names and number of unique artists in playlists that contain more tracks than the average playlist size.",
            "SELECT p.Name, COUNT(DISTINCT al.ArtistId) FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name"
        ),
        (
            "Which playlists containing more tracks than average have tracks from more than 50 different artists? Return their names.",
            "SELECT p.Name FROM Playlist p JOIN PlaylistTrack pt ON p.PlaylistId = pt.PlaylistId JOIN Track t ON pt.TrackId = t.TrackId JOIN Album al ON t.AlbumId = al.AlbumId WHERE p.PlaylistId IN (SELECT PlaylistId FROM PlaylistTrack GROUP BY PlaylistId HAVING COUNT(TrackId) > (SELECT AVG(cnt) FROM (SELECT COUNT(TrackId) AS cnt FROM PlaylistTrack GROUP BY PlaylistId))) GROUP BY p.PlaylistId, p.Name HAVING COUNT(DISTINCT al.ArtistId) > 50"
        )
    ]
    
    for q, s in aggregate_templates:
        pairs.append({"question": q, "sql": s, "bucket": "L5"})

    # -------------------------------------------------------------
    # Verification & Writing
    # -------------------------------------------------------------
    print(f"Total generated pairs: {len(pairs)}")
    if len(pairs) != 200:
        raise ValueError(f"Expected exactly 200 pairs, but got {len(pairs)}")
        
    verified_pairs = []
    for idx, pair in enumerate(pairs):
        q = pair["question"]
        s = pair["sql"]
        b = pair["bucket"]
        
        # Quality rule checks:
        # 1. Single line SQL
        if "\n" in s or "\r" in s:
            raise ValueError(f"SQL contains newline character: {s}")
            
        # 2. No trailing semicolon
        if s.endswith(";"):
            raise ValueError(f"SQL ends with a semicolon: {s}")
            
        # 3. Question length >= 5 words
        if len(q.split()) < 5:
            raise ValueError(f"Question is too short: {q}")
            
        # 4. Valid SQLite executing and returning >= 1 row
        try:
            cursor.execute(s)
            res = cursor.fetchall()
            if len(res) == 0:
                raise ValueError(f"Query returned 0 rows for question: {q}\nSQL: {s}")
        except Exception as e:
            raise ValueError(f"Query failed to execute: {e}\nQuestion: {q}\nSQL: {s}")
            
        verified_pairs.append(pair)
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for pair in verified_pairs:
            f.write(json.dumps(pair) + '\n')
            
    print(f"Successfully wrote {len(verified_pairs)} verified pairs to {output_path}")

if __name__ == '__main__':
    main()
