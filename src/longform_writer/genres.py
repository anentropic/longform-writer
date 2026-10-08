"""
The genres genres.yaml held when genres moved into the database (schema version 16).

Upgrading a database to that version adds them (`db._add_shipped_genres`), so the catalogue
carries over; they're edited in the Genres tab from then on. A new database starts empty.
Their example story prompts were dropped with genres.yaml.
"""

from longform_writer.domain import Genre

SHIPPED_GENRES = (
    Genre("Mythology-Inspired"),
    Genre("Sci-Fi First Contact"),
    Genre("Darkly Comic British YA"),
    Genre("Space Western"),
    Genre("Possession Horror"),
    Genre("Pulp Revenge Tale"),
    Genre(
        "Erotica",
        background="Setting: Fantasy",
        guidance={
            "brainstorm": (
                "Erotica is not just a story where sex happens. It must work on a conventional "
                "level (plot, character, prose etc) but also fulfilling the promise of the genre "
                "- the conventional writing craft is deployed in service of creating an erotic "
                "mood which repeatedly intensifies as the story proceeds.\n"
                "The conventional plot layer is a long through arc. The 'erotic arc' runs "
                "parallel to this on a shorter cadence with a 'rising sawtooth' structure, each "
                "peak ratchets up the erotic intensity to a higher level, multiple climaxes, "
                "each sexier than the last."
            ),
            "critique": (
                "Sex doesn't just happen, each character's motivations within each scene must be "
                "well grounded. Attraction and arousal proceed first on an emotional level, then "
                "the physical follows from that, The conventional plot serves to drive the "
                "erotic arc. Longer stories > 4 chapters should have multiple peaks. If total is "
                "longer than 8 chapters then we may introduce a pause in the erotic arc, a reset "
                "to a lower level so that the ratchet can start over again before reaching the "
                "final climax.\n"
                "In a longer story with multiple peaks the erotic pacing is critical, early "
                "peaks may need to be toned down so that there is still somewhere left to "
                "escalate to for the final climax without making it way over the top."
            ),
            "chapter": (
                "If there is a sex scene, take time to linger on the details - emotional, "
                "sensory, how their bodies look, how they feel in themselves and to each other. "
                "Don't neglect the characters' psychological motivations and effects before "
                "during and after the sex scene.\n"
                "Ensure that physical details and 'dirty talk' etc are all logically coherent. "
                "Whatever the current erotic arc and meta intensity level, the sex scene should "
                "still build from a reasonable starting point and not go 'straight to 100'.\n"
                "Sex scenes involving female characters should take care to describe actions, "
                "physical and verbal responses that reflect what women actually enjoy, how their "
                "bodies actually work.\n"
                "Avoid overwrought cliches of porn writing."
            ),
            "chapter_last": (
                "Generally the story should end on an erotic high.\n"
                "If there is a sex scene, take time to linger on the details - emotional, "
                "sensory, how their bodies look, how they feel in themselves and to each other. "
                "Don't neglect the characters' psychological motivations and effects before "
                "during and after the sex scene.\n"
                "Ensure that physical details and 'dirty talk' etc are all logically coherent. "
                "Whatever the current erotic arc and meta intensity level, the sex scene should "
                "still build from a reasonable starting point and not go 'straight to 100'.\n"
                "Sex scenes involving female characters should take care to describe actions, "
                "physical and verbal responses that reflect what women actually enjoy, how their "
                "bodies actually work.\n"
                "Avoid overwrought cliches of porn writing."
            ),
        },
    ),
    Genre("Cozy-Horror Post-Apocalyptic Survival"),
    Genre("Victorian Romance"),
    Genre("Romance"),
    Genre("Classic Sci-Fi"),
)
