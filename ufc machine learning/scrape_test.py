from UFC_Data_Scraper.scraper import Ufc_Data_Scraper
import json

scraper = Ufc_Data_Scraper()
fighters = []
try:
    fighters = scraper.get_all_fighters()  # may raise at the very end
except Exception as e:
    print("Scraper ended with:", e)

print("Fetched fighters:", len(fighters))
with open("fighters_dump.json", "w") as f:
    json.dump(fighters, f)
print("Saved fighters_dump.json")

## for some reason it just doesn't work, it downloads but it doesn't save to the file, i'm going to switch to a
## better alternetive