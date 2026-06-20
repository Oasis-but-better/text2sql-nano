import sqlite3
import json
import random
import os

db_path = "data/chinook.sqlite"
output_path = "data/raw_pairs/batch_ext_pro_L5_14.jsonl"

# Ensure the output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Connect to database
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Variables to use (extracted directly from DB to maximize matches)
countries = ['Argentina', 'Australia', 'Austria', 'Belgium', 'Brazil', 'Canada', 'Chile', 'Czech Republic', 'Denmark', 'Finland', 'France', 'Germany', 'Hungary', 'India', 'Ireland', 'Italy', 'Netherlands', 'Norway', 'Poland', 'Portugal', 'Spain', 'Sweden', 'USA', 'United Kingdom']
cities = ['Amsterdam', 'Bangalore', 'Berlin', 'Bordeaux', 'Boston', 'Brasília', 'Brussels', 'Budapest', 'Buenos Aires', 'Chicago', 'Copenhagen', 'Cupertino', 'Delhi', 'Dijon', 'Dublin', 'Edinburgh', 'Edmonton', 'Fort Worth', 'Frankfurt', 'Halifax', 'Helsinki', 'Lisbon', 'London', 'Lyon', 'Madison', 'Madrid', 'Montréal', 'Mountain View', 'New York', 'Orlando', 'Oslo', 'Ottawa', 'Paris', 'Porto', 'Prague', 'Redmond', 'Reno', 'Rio de Janeiro', 'Rome', 'Salt Lake City', 'Santiago', 'Sidney', 'Stockholm', 'Stuttgart', 'São José dos Campos', 'São Paulo', 'Toronto', 'Tucson', 'Vancouver', 'Vienne', 'Warsaw', 'Winnipeg', 'Yellowknife']
reps = [
    ('Jane', 'Peacock'),
    ('Margaret', 'Park'),
    ('Steve', 'Johnson')
]
genres = ['Rock', 'Jazz', 'Metal', 'Latin', 'Blues', 'Classical', 'Pop', 'Reggae', 'Alternative & Punk', 'Bossa Nova']
artists = ['Iron Maiden', 'U2', 'Led Zeppelin', 'Metallica', 'Deep Purple', 'Pearl Jam', 'Van Halen', 'Faith No More', 'Red Hot Chili Peppers', 'Eric Clapton', 'Queen', 'Foo Fighters', "Guns N' Roses", 'The Rolling Stones', 'R.E.M.', 'Creedence Clearwater Revival', 'Audioslave', 'Miles Davis', 'Kiss', 'Smashing Pumpkins', 'Green Day', 'Ozzy Osbourne']
composers = ['Steve Harris', 'Billy Corgan', 'Kurt Cobain', 'Miles Davis', 'Gilberto Gil', 'Chris Cornell', 'Chico Science', 'Renato Russo', 'J.C. Fogerty', 'Herbert Vianna']
media_types = ['MPEG audio file', 'Protected AAC audio file', 'Purchased AAC audio file', 'AAC audio file']
years = ['2021', '2022', '2023', '2024', '2025']
spends = [20, 25, 30, 35, 38, 40, 42, 45]
avg_spends = [4.5, 5.0, 5.5, 6.0]
num_tracks = [15, 20, 25, 30, 35]
num_genres = [2, 3, 4]
num_artists = [2, 3, 4, 5]

# Templates
templates = []

# Template 1: Country filter (joins Customer + Invoice)
templates.append({
    "q": [
        "Which customers from {country} (first and last name) have an invoice count higher than 5?",
        "List the first and last names of customers residing in {country} who have more than 5 invoices.",
        "Provide the first and last name of all customers in {country} who have an invoice count exceeding 5."
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE c.Country = '{country}' GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "country"
})

# Template 2: City filter (joins Customer + Invoice)
templates.append({
    "q": [
        "Find the first name, last name, and email address of customers from {city} with more than 5 invoices.",
        "List the first name, last name, and email for customers in {city} who have an invoice count higher than 5.",
        "For customers in {city} with over 5 invoices, what are their first names, last names, and emails?"
    ],
    "sql": "SELECT c.FirstName, c.LastName, c.Email FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE c.City = '{city}' GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "city"
})

# Template 3: Support rep filter (joins Customer + Employee + Invoice)
templates.append({
    "q": [
        "Which customers (first and last name) are supported by the representative {rep_first} {rep_last} and have an invoice count higher than 5?",
        "Find the first and last names of customers whose support agent is {rep_first} {rep_last} and who have more than 5 invoices.",
        "Show the first and last names of all customers managed by support rep {rep_first} {rep_last} who have an invoice count exceeding 5."
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Employee AS e ON c.SupportRepId = e.EmployeeId JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE e.FirstName = '{rep_first}' AND e.LastName = '{rep_last}' GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "rep"
})

# Template 4: Country filter with Total Spend (joins Customer + Invoice)
templates.append({
    "q": [
        "Get the first name, last name, and total sales for customers in {country} who have an invoice count higher than 5.",
        "List the first name, last name, and sum of invoice totals for customers from {country} with more than 5 invoices.",
        "What are the first names, last names, and cumulative invoice totals of customers in {country} having more than 5 invoices?"
    ],
    "sql": "SELECT c.FirstName, c.LastName, SUM(i.Total) FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE c.Country = '{country}' GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "country_spend"
})

# Template 5: City filter with Avg Spend (joins Customer + Invoice)
templates.append({
    "q": [
        "Show the first name, last name, and average invoice total of customers with more than 5 invoices who live in {city}.",
        "For customers in {city} who have an invoice count higher than 5, list their first name, last name, and average invoice amount.",
        "What is the first name, last name, and average invoice total for each customer in {city} with more than 5 invoices?"
    ],
    "sql": "SELECT c.FirstName, c.LastName, AVG(i.Total) FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE c.City = '{city}' GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "city_avg"
})

# Template 6: Country + Rep join
templates.append({
    "q": [
        "List the first name, last name, and support rep first and last name of customers who have more than 5 invoices and live in {country}.",
        "Get the first name, last name, and support representative's first and last name for customers in {country} with an invoice count higher than 5.",
        "Which customers in {country} have more than 5 invoices? Show their first name, last name, along with their support representative's first and last name."
    ],
    "sql": "SELECT c.FirstName, c.LastName, e.FirstName, e.LastName FROM Customer AS c JOIN Employee AS e ON c.SupportRepId = e.EmployeeId JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE c.Country = '{country}' GROUP BY c.CustomerId, e.EmployeeId HAVING COUNT(i.InvoiceId) > 5",
    "type": "country_rep"
})

# Template 7: Max Invoice Total per Customer
templates.append({
    "q": [
        "What is the maximum invoice total among customers with more than 5 invoices who are from {country}?",
        "List the first name, last name, and maximum invoice total for customers from {country} who have an invoice count higher than 5.",
        "Find the highest invoice amount for each customer in {country} who has more than 5 invoices, returning their first and last names."
    ],
    "sql": "SELECT c.FirstName, c.LastName, MAX(i.Total) FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE c.Country = '{country}' GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "max_total"
})

# Template 8: Min Spend Threshold (joins Customer + Invoice)
templates.append({
    "q": [
        "Which customers with more than 5 invoices have spent a total of more than {spend} dollars?",
        "Find the first and last name of customers whose invoice count is higher than 5 and who have a total expenditure above {spend} dollars.",
        "List the customers (first and last name) with an invoice count greater than 5 and total purchases exceeding {spend} dollars."
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5 AND SUM(i.Total) > {spend}",
    "type": "min_spend"
})

# Template 9: Min Spend Threshold + Invoice Count
templates.append({
    "q": [
        "List the customer name (first and last) and the number of invoices they have, for all customers with an invoice count higher than 5 and total spending over {spend}.",
        "Show the first name, last name, and count of invoices for customers who have more than 5 invoices and total spend exceeding {spend} dollars.",
        "For customers whose total purchases are greater than {spend} dollars and who have more than 5 invoices, list their first name, last name, and invoice count."
    ],
    "sql": "SELECT c.FirstName, c.LastName, COUNT(i.InvoiceId) FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5 AND SUM(i.Total) > {spend}",
    "type": "spend_count"
})

# Template 10: Avg Spend Threshold
templates.append({
    "q": [
        "Show the customer first name, last name, and average invoice total for customers with more than 5 invoices and average spending above {avg_spend}.",
        "Which customers (first and last name) have an invoice count higher than 5 and an average invoice total exceeding {avg_spend} dollars?",
        "List the first name, last name, and average invoice amount for customers with more than 5 invoices who average more than {avg_spend} dollars per invoice."
    ],
    "sql": "SELECT c.FirstName, c.LastName, AVG(i.Total) FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5 AND AVG(i.Total) > {avg_spend}",
    "type": "avg_spend_threshold"
})

# Template 11: Genre purchase (joins Customer + Invoice + InvoiceLine + Track + Genre)
templates.append({
    "q": [
        "Find the first and last names of customers who have more than 5 invoices and have bought tracks from the {genre} genre.",
        "Which customers (first and last name) have an invoice count higher than 5 and purchased at least one {genre} track?",
        "List the first and last name of customers with more than 5 invoices who have purchased {genre} music."
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId JOIN InvoiceLine AS il ON i.InvoiceId = il.InvoiceId JOIN Track AS t ON il.TrackId = t.TrackId JOIN Genre AS g ON t.GenreId = g.GenreId WHERE g.Name = '{genre}' GROUP BY c.CustomerId HAVING COUNT(DISTINCT i.InvoiceId) > 5",
    "type": "genre"
})

# Template 12: Artist purchase (joins Customer + Invoice + InvoiceLine + Track + Album + Artist)
templates.append({
    "q": [
        "Which customers (first and last name) have an invoice count higher than 5 and bought music by {artist}?",
        "Find the first and last name of customers who have more than 5 invoices and have purchased tracks by the artist {artist}.",
        "List the first and last names of customers with more than 5 invoices who purchased music from {artist}."
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId JOIN InvoiceLine AS il ON i.InvoiceId = il.InvoiceId JOIN Track AS t ON il.TrackId = t.TrackId JOIN Album AS al ON t.AlbumId = al.AlbumId JOIN Artist AS ar ON al.ArtistId = ar.ArtistId WHERE ar.Name = '{artist}' GROUP BY c.CustomerId HAVING COUNT(DISTINCT i.InvoiceId) > 5",
    "type": "artist"
})

# Template 13: Composer purchase (joins Customer + Invoice + InvoiceLine + Track)
templates.append({
    "q": [
        "List the first and last name of customers with more than 5 invoices who have purchased tracks composed by {composer}.",
        "Find the first name and last name of customers whose invoice count is higher than 5 and who bought music composed by {composer}.",
        "Which customers (first and last name) have more than 5 invoices and purchased tracks written by {composer}?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId JOIN InvoiceLine AS il ON i.InvoiceId = il.InvoiceId JOIN Track AS t ON il.TrackId = t.TrackId WHERE t.Composer = '{composer}' GROUP BY c.CustomerId HAVING COUNT(DISTINCT i.InvoiceId) > 5",
    "type": "composer"
})

# Template 14: Media type purchase
templates.append({
    "q": [
        "List the names (first and last) of customers with an invoice count higher than 5 who have bought tracks of media type '{media_type}'.",
        "Find the first and last name of customers who have more than 5 invoices and have purchased music in the '{media_type}' format.",
        "Which customers (first and last name) with an invoice count exceeding 5 purchased tracks having '{media_type}' as their media type?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId JOIN InvoiceLine AS il ON i.InvoiceId = il.InvoiceId JOIN Track AS t ON il.TrackId = t.TrackId JOIN MediaType AS m ON t.MediaTypeId = m.MediaTypeId WHERE m.Name = '{media_type}' GROUP BY c.CustomerId HAVING COUNT(DISTINCT i.InvoiceId) > 5",
    "type": "media_type"
})

# Template 15: Billing country filter
templates.append({
    "q": [
        "Which customers with an invoice count higher than 5 have their billing country equal to '{country}'?",
        "List the first and last name of customers with more than 5 invoices whose billing country is {country}.",
        "Find the first name and last name of customers who have more than 5 invoices and whose invoices were billed to {country}."
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE i.BillingCountry = '{country}' GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "billing_country"
})

# Template 16: Billing city filter with count
templates.append({
    "q": [
        "Find the customer first and last name and total number of invoices, for those with more than 5 invoices whose billing city is '{city}'.",
        "List the first name, last name, and count of invoices for customers with an invoice count higher than 5, where the invoices were billed to {city}.",
        "Show the first name, last name, and total invoices for customers who have more than 5 invoices and a billing city of {city}."
    ],
    "sql": "SELECT c.FirstName, c.LastName, COUNT(i.InvoiceId) FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE i.BillingCity = '{city}' GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "billing_city"
})

# Template 17: Purchased in specific year (conditional aggregation)
templates.append({
    "q": [
        "List the first and last names of customers who have more than 5 invoices and made a purchase in the year {year}.",
        "Find the first and last name of customers with more than 5 invoices who have at least one invoice from the year {year}.",
        "Which customers (first and last name) have an invoice count higher than 5 and purchased music in the year {year}?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5 AND SUM(CASE WHEN strftime('%Y', i.InvoiceDate) = '{year}' THEN 1 ELSE 0 END) >= 1",
    "type": "year_purchase"
})

# Template 18: Sum spent in specific year (conditional aggregation)
templates.append({
    "q": [
        "Show the first name, last name, and total amount spent on invoices in the year {year} by customers who have more than 5 invoices in total.",
        "List the first and last names of customers with an invoice count higher than 5, along with the total sum they spent in the year {year}.",
        "For customers who have more than 5 invoices, list their first name, last name, and the sum of their invoice totals from {year}."
    ],
    "sql": "SELECT c.FirstName, c.LastName, SUM(CASE WHEN strftime('%Y', i.InvoiceDate) = '{year}' THEN i.Total ELSE 0 END) FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "year_spend"
})

# Template 19: Total spend above overall average spend
templates.append({
    "q": [
        "List the first and last name of customers with more than 5 invoices whose total spend is greater than the average invoice total of all invoices in the system.",
        "Find the first and last name of customers who have an invoice count higher than 5 and whose total expenditure is higher than the overall average invoice total.",
        "Which customers (first and last name) with more than 5 invoices have spent a total sum greater than the average amount of all individual invoices?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5 AND SUM(i.Total) > (SELECT AVG(Total) FROM Invoice)",
    "type": "above_avg_spend"
})

# Template 20: Avg spend above overall average spend
templates.append({
    "q": [
        "For customers with more than 5 invoices, list those whose average invoice total is higher than the overall average invoice total.",
        "List the first and last names of customers with more than 5 invoices who have an average invoice amount greater than the overall average of all invoices.",
        "Which customers (first and last name) have an invoice count higher than 5 and an average spend per invoice higher than the average invoice total across the database?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5 AND AVG(i.Total) > (SELECT AVG(Total) FROM Invoice)",
    "type": "above_avg_avg"
})

# Template 21: Customer in same country as support rep
templates.append({
    "q": [
        "Find the customer first and last name, customer country, and total spending for customers with more than 5 invoices who reside in the same country as their support representative.",
        "List the first name, last name, country, and total spend for all customers with an invoice count higher than 5 who live in the same country as their assigned sales agent.",
        "Show the first name, last name, country, and total spending of customers with more than 5 invoices who reside in the same country as their support rep."
    ],
    "sql": "SELECT c.FirstName, c.LastName, c.Country, SUM(i.Total) FROM Customer AS c JOIN Employee AS e ON c.SupportRepId = e.EmployeeId JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE c.Country = e.Country GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "same_country"
})

# Template 22: Customer in different country than support rep
templates.append({
    "q": [
        "List the first and last name of customers with more than 5 invoices who reside in a different country than their support representative.",
        "Which customers (first and last name) with an invoice count higher than 5 live in a country different from their support agent?",
        "Find the first and last names of customers who have more than 5 invoices and do not live in the same country as their support representative."
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Employee AS e ON c.SupportRepId = e.EmployeeId JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE c.Country <> e.Country GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5",
    "type": "diff_country"
})

# Template 23: Customer track count threshold
templates.append({
    "q": [
        "List the first and last names of customers who have an invoice count higher than 5 and have bought more than {num} tracks in total.",
        "Find the first name and last name of customers with more than 5 invoices who purchased more than {num} tracks across all their invoices.",
        "Which customers (first and last name) have an invoice count greater than 5 and have bought over {num} tracks?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId JOIN InvoiceLine AS il ON i.InvoiceId = il.InvoiceId GROUP BY c.CustomerId HAVING COUNT(DISTINCT i.InvoiceId) > 5 AND COUNT(il.InvoiceLineId) > {num}",
    "type": "track_count"
})

# Template 24: Customer genre spend threshold
templates.append({
    "q": [
        "What are the first and last names of customers who have more than 5 invoices and have spent more than {spend} dollars on tracks from the '{genre}' genre?",
        "Find the first and last name of customers with an invoice count higher than 5 who have spent over {spend} dollars on {genre} tracks.",
        "Which customers (first and last name) with more than 5 invoices have a total expenditure exceeding {spend} dollars on the {genre} genre?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId JOIN InvoiceLine AS il ON i.InvoiceId = il.InvoiceId JOIN Track AS t ON il.TrackId = t.TrackId JOIN Genre AS g ON t.GenreId = g.GenreId WHERE g.Name = '{genre}' GROUP BY c.CustomerId HAVING COUNT(DISTINCT i.InvoiceId) > 5 AND SUM(il.UnitPrice * il.Quantity) > {spend}",
    "type": "genre_spend"
})

# Template 25: Unique genre count threshold
templates.append({
    "q": [
        "List the first and last names of customers who have an invoice count higher than 5 and have bought tracks from more than {num} different genres.",
        "Find the first and last name of customers with more than 5 invoices who have purchased tracks representing more than {num} genres.",
        "Which customers (first and last name) have more than 5 invoices and bought tracks from over {num} distinct genres?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId JOIN InvoiceLine AS il ON i.InvoiceId = il.InvoiceId JOIN Track AS t ON il.TrackId = t.TrackId GROUP BY c.CustomerId HAVING COUNT(DISTINCT i.InvoiceId) > 5 AND COUNT(DISTINCT t.GenreId) > {num}",
    "type": "unique_genres"
})

# Template 26: Unique artist count threshold
templates.append({
    "q": [
        "List the first and last names of customers who have more than 5 invoices and have purchased tracks from more than {num} different artists.",
        "Find the first name and last name of customers with an invoice count higher than 5 who bought tracks from more than {num} distinct artists.",
        "Which customers (first and last name) have an invoice count greater than 5 and have purchased songs by more than {num} artists?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId JOIN InvoiceLine AS il ON i.InvoiceId = il.InvoiceId JOIN Track AS t ON il.TrackId = t.TrackId JOIN Album AS al ON t.AlbumId = al.AlbumId GROUP BY c.CustomerId HAVING COUNT(DISTINCT i.InvoiceId) > 5 AND COUNT(DISTINCT al.ArtistId) > {num}",
    "type": "unique_artists"
})

# Template 27: Customer total spending exceeds combined country total spending
templates.append({
    "q": [
        "List the first and last names of customers who have more than 5 invoices and have a total spending greater than the total spending of all customers in {country}.",
        "Find the first and last name of customers with an invoice count higher than 5 whose total spending exceeds the combined spending of all customers from {country}.",
        "Which customers (first and last name) have more than 5 invoices and a total purchase amount that is greater than the total sales from all customers in {country}?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5 AND SUM(i.Total) > (SELECT SUM(inv.Total) FROM Invoice AS inv JOIN Customer AS cust ON inv.CustomerId = cust.CustomerId WHERE cust.Country = '{country}')",
    "type": "exceeds_country"
})

# Template 28: Customer average spending exceeds country average spending
templates.append({
    "q": [
        "List the first and last name of customers who have an invoice count higher than 5 and whose average invoice total is greater than the average invoice total of customers from {country}.",
        "Find the first name and last name of customers with more than 5 invoices whose average spending per invoice is higher than the average invoice total of customers residing in {country}.",
        "Which customers (first and last name) with an invoice count higher than 5 have an average invoice amount that exceeds the average invoice amount for all customers from {country}?"
    ],
    "sql": "SELECT c.FirstName, c.LastName FROM Customer AS c JOIN Invoice AS i ON c.CustomerId = i.CustomerId GROUP BY c.CustomerId HAVING COUNT(i.InvoiceId) > 5 AND AVG(i.Total) > (SELECT AVG(inv.Total) FROM Invoice AS inv JOIN Customer AS cust ON inv.CustomerId = cust.CustomerId WHERE cust.Country = '{country}')",
    "type": "exceeds_country_avg"
})

# Template 29: Customer support rep city matches
templates.append({
    "q": [
        "List the first name, last name, and city of customers with more than 5 invoices, along with their support representative's city, for all customers who do not live in the same city as their support rep.",
        "Find the customer first name, last name, customer city, and support representative's city for customers with more than 5 invoices who reside in a different city than their support rep.",
        "Show the first name, last name, city, and support representative's city of customers with more than 5 invoices whose home city does not match their support representative's city."
    ],
    "sql": "SELECT c.FirstName, c.LastName, c.City, e.City FROM Customer AS c JOIN Employee AS e ON c.SupportRepId = e.EmployeeId JOIN Invoice AS i ON c.CustomerId = i.CustomerId WHERE c.City <> e.City GROUP BY c.CustomerId, e.EmployeeId HAVING COUNT(i.InvoiceId) > 5",
    "type": "diff_city"
})

# Template 30: Support rep has customer count threshold (nested subquery with HAVING COUNT > 5)
templates.append({
    "q": [
        "List the support representatives (first and last name) who support more than {num} customers with more than 5 invoices each.",
        "Find the first name and last name of support representatives who manage more than {num} customers that have an invoice count higher than 5.",
        "Which sales support agents (first and last name) support over {num} clients with more than 5 invoices?"
    ],
    "sql": "SELECT e.FirstName, e.LastName FROM Employee AS e JOIN Customer AS c ON e.EmployeeId = c.SupportRepId WHERE c.CustomerId IN (SELECT CustomerId FROM Invoice GROUP BY CustomerId HAVING COUNT(InvoiceId) > 5) GROUP BY e.EmployeeId HAVING COUNT(c.CustomerId) > {num}",
    "type": "rep_threshold"
})

# Collect all candidates systematically to avoid random search limits
candidates = []
seen_questions = set()
seen_sqls = set()

def add_pair(q_text, sql_text):
    sql_clean = sql_text.strip().replace('\n', ' ')
    if sql_clean.endswith(';'):
        sql_clean = sql_clean[:-1]
    
    if q_text in seen_questions or sql_clean in seen_sqls:
        return
        
    try:
        cursor.execute(sql_clean)
        rows = cursor.fetchall()
        if len(rows) >= 1:
            pair = {
                "question": q_text,
                "sql": sql_clean,
                "bucket": "L5"
            }
            candidates.append(pair)
            seen_questions.add(q_text)
            seen_sqls.add(sql_clean)
    except Exception as e:
        pass

# Loop systematically over all templates and variables
for t in templates:
    t_type = t['type']
    
    if t_type == "country":
        for country in countries:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(country=country), t['sql'].format(country=country))
                
    elif t_type == "city":
        for city in cities:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(city=city), t['sql'].format(city=city))
                
    elif t_type == "rep":
        for rep_first, rep_last in reps:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(rep_first=rep_first, rep_last=rep_last), t['sql'].format(rep_first=rep_first, rep_last=rep_last))
                
    elif t_type == "country_spend":
        for country in countries:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(country=country), t['sql'].format(country=country))
                
    elif t_type == "city_avg":
        for city in cities:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(city=city), t['sql'].format(city=city))
                
    elif t_type == "country_rep":
        for country in countries:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(country=country), t['sql'].format(country=country))
                
    elif t_type == "max_total":
        for country in countries:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(country=country), t['sql'].format(country=country))
                
    elif t_type == "min_spend":
        for spend in spends:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(spend=spend), t['sql'].format(spend=spend))
                
    elif t_type == "spend_count":
        for spend in spends:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(spend=spend), t['sql'].format(spend=spend))
                
    elif t_type == "avg_spend_threshold":
        for avg_spend in avg_spends:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(avg_spend=avg_spend), t['sql'].format(avg_spend=avg_spend))
                
    elif t_type == "genre":
        for genre in genres:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(genre=genre), t['sql'].format(genre=genre))
                
    elif t_type == "artist":
        for artist in artists:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(artist=artist), t['sql'].format(artist=artist))
                
    elif t_type == "composer":
        for composer in composers:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(composer=composer), t['sql'].format(composer=composer))
                
    elif t_type == "media_type":
        for media_type in media_types:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(media_type=media_type), t['sql'].format(media_type=media_type))
                
    elif t_type == "billing_country":
        for country in countries:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(country=country), t['sql'].format(country=country))
                
    elif t_type == "billing_city":
        for city in cities:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(city=city), t['sql'].format(city=city))
                
    elif t_type == "year_purchase":
        for year in years:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(year=year), t['sql'].format(year=year))
                
    elif t_type == "year_spend":
        for year in years:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(year=year), t['sql'].format(year=year))
                
    elif t_type == "above_avg_spend":
        for q_tmpl in t['q']:
            add_pair(q_tmpl, t['sql'])
            
    elif t_type == "above_avg_avg":
        for q_tmpl in t['q']:
            add_pair(q_tmpl, t['sql'])
            
    elif t_type == "same_country":
        for q_tmpl in t['q']:
            add_pair(q_tmpl, t['sql'])
            
    elif t_type == "diff_country":
        for q_tmpl in t['q']:
            add_pair(q_tmpl, t['sql'])
            
    elif t_type == "track_count":
        for num in num_tracks:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(num=num), t['sql'].format(num=num))
                
    elif t_type == "genre_spend":
        for genre in genres:
            for spend in [5, 10, 15]:
                for q_tmpl in t['q']:
                    add_pair(q_tmpl.format(genre=genre, spend=spend), t['sql'].format(genre=genre, spend=spend))
                    
    elif t_type == "unique_genres":
        for num in num_genres:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(num=num), t['sql'].format(num=num))
                
    elif t_type == "unique_artists":
        for num in num_artists:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(num=num), t['sql'].format(num=num))
                
    elif t_type == "exceeds_country":
        for country in countries:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(country=country), t['sql'].format(country=country))
                
    elif t_type == "exceeds_country_avg":
        for country in countries:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(country=country), t['sql'].format(country=country))
                
    elif t_type == "diff_city":
        for q_tmpl in t['q']:
            add_pair(q_tmpl, t['sql'])
            
    elif t_type == "rep_threshold":
        for num in [1, 2]:
            for q_tmpl in t['q']:
                add_pair(q_tmpl.format(num=num), t['sql'].format(num=num))

print(f"Total valid candidate pairs generated: {len(candidates)}")

# Shuffle candidates to ensure template/variable diversity in the final set of 200
random.seed(1337)
random.shuffle(candidates)

selected_pairs = candidates[:200]
print(f"Selected exactly {len(selected_pairs)} pairs to save.")

# Write to output file
with open(output_path, "w", encoding="utf-8") as f:
    for pair in selected_pairs:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

conn.close()
print("Generation and writing process completed successfully.")
