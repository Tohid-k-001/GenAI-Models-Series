from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel 
from typing import List,Optional
from langchain_core.output_parsers import PydanticOutputParser
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model = 'openai/gpt-oss-120b',temperature=0.2)

class Movie(BaseModel):
    title: str 
    release_year : Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


parser = PydanticOutputParser(pydantic_object=Movie)


prompt = ChatPromptTemplate.from_messages([
    ('system',"""
Extract movie information from the paragraph
     {format_instructions}
"""),
("human","{paragraph}") 
]
)



para = input("Give your paragraph : ")

final_prompt = prompt.invoke(
    {"paragraph" : para,
     'format_instructions': parser.get_format_instructions()
     }
)

response = model.invoke(final_prompt)
movie_data = parser.parse(response.content)

print("\n\n-------------------------------------Movie Information Extracted: ---------------------------\n\n")
print(movie_data)


""" 
Paragraphs for testing :

1. Forget everything you knew about The Velvet Job (working title: Midnight in Antwerp), because A24 and Canal+ just dropped the wildest caper of the decade!! Directed by Belgian auteur Luc Moreau (best known for 2019’s Cannes winner Les Ombres, 104m), The Velvet Job—which clocks in at a tight 1 hour 52 minutes (112 mins) and carries an R rating for pervasive language, drug use, and brief graphic violence—follows a washed-up classical cellist (Julian Thorne) and a rogue art restorer (Sienna Miller-Vance, no relation to the Echoes director lol) attempting to swap a priceless Vermeer during a Brussels blackout. Honestly, I went into the Toronto International Film Festival (TIFF) premiere on Sept 9, 2026 expecting a dry European art-house snoozer, and instead I laughed until my ribs hurt!! 💀🎻 While Variety praised its "razor-sharp pacing and jazz-infused score" (Metacritic: 79/100 across 34 critics), Sight & Sound knocked it down to 3 out of 5 stars, arguing the final heist drags. Originally slated for October, the wide theatrical rollout is now locked for November 20, 2026 (France: Dec 2, 2026; streaming exclusively on MUBI starting Feb 2027). Production budget: €18.5 million (approx. $20.1M USD). Early festival buzz projects a modest $6.5M US opening. Cast also features Devon Brooks as Inspector Claes, Mateo Silva, and veteran actor Henri Dupont. Genres: Dark Comedy / Crime / Thriller | Spoken Languages: English, French, Dutch | Country: Belgium, France, USA | TMDb: 884102 | </div> #TheVelvetJob #TIFF26 #IndieFilm #FilmCriticism


2.Stellaris Pictures is thrilled to announce that Echoes of the Horizon (dir. Elena Vance, runtime: 2h 18m / 138 mins) finally hits theaters nationwide this Friday!! Starring Marcus Sterling as Captain Kaelen Vance and newcomer Maya Lin as Dr. Aris Thorne, this sci-fi thriller explores a stranded deep-space crew discovering an ancient signal near Kepler-186f. Wait—let me pause the official PR fluff for a second because I just walked out of the early IMAX screening in Austin and WOW, my mind is completely blown 🤯. Look, if you read my blog CinemaPulse regularly, you know I hated Vance's last flick (Neon Dust, 2022), which felt bloated at $140M, and honestly, the first 20 minutes of Echoes drag a bit with heavy exposition... BUT once the third-act twist hits around the 95-minute mark, it turns into an absolute masterpiece!! Critics seem mostly on board too: Rotten Tomatoes currently sits at 88% (based on 142 reviews) with a 4.1/5 audience score on Letterboxd, though The Daily Chronicle gave it a harsh 2/5 stars calling it "derivative of Interstellar and Arrival." Rated PG-13 for intense sci-fi violence and brief strong language. Budget: est. $85 million. Box office tracking: $28M–$32M opening weekend (Nov 16, 2025; UK release: Dec 5, 2025). Genres: Sci-Fi, Mystery, Drama | Language: English | Aspect Ratio: 2.39:1 | IMDb ID: tt9843210 | Tags: #EchoesOfTheHorizon #SciFiMovies #ElenaVance #MovieReview. 

"""

