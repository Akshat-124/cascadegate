"""Build the golden dataset (#11): evals/dataset.jsonl + dataset.meta.json.

All prompts and expected answers are original to this repo — written
out in full below, or composed from reviewed templates with curated
seed values (arithmetic answers are computed, never typed, so they
cannot drift). Nothing is copied from an external dataset.

Regenerate after editing seeds:

    python -m evals.build_dataset

Then review the diff like code and bump DATASET_VERSION if items
changed: results are only comparable within one dataset version.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date

from evals.dataset import DATASET_PATH, META_PATH, DatasetItem, Expected

DATASET_VERSION = "golden-v1"
CREATED = date(2026, 12, 26)

DIFFICULTIES = ("easy", "medium", "hard")


def _difficulty(index: int, offset: int = 0) -> str:
    return DIFFICULTIES[(index + offset) % 3]


def _item(category, index, prompt, expected, rubric, source, offset=0):
    return DatasetItem(
        id=f"{category}-{index + 1:03d}",
        category=category,
        difficulty=_difficulty(index, offset),
        prompt=prompt,
        expected=expected,
        rubric=rubric,
        source=source,
    )


# --- simple_qa: handwritten question/answer pairs ---------------------------
_QA = [
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Australia?", "Canberra"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What gas do plants absorb from the air for photosynthesis?", "carbon dioxide"),
    ("How many continents are there on Earth?", "seven"),
    ("What is the largest ocean on Earth?", "Pacific"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
    ("What is the chemical symbol for gold?", "Au"),
    ("At what temperature Celsius does water boil at sea level?", "100"),
    ("Which organ pumps blood through the human body?", "heart"),
    ("What is the longest river in the world?", "Nile"),
    ("How many sides does a hexagon have?", "six"),
    ("Which language is primarily spoken in Brazil?", "Portuguese"),
    ("What force keeps planets in orbit around the Sun?", "gravity"),
    ("What is the powerhouse of the cell?", "mitochondria"),
    ("Which country is home to the kangaroo?", "Australia"),
    ("What do bees collect from flowers to make honey?", "nectar"),
    ("How many minutes are there in three hours?", "180"),
    ("Which metal is liquid at room temperature?", "mercury"),
    ("What is the main ingredient in guacamole?", "avocado"),
    ("Which instrument measures earthquakes?", "seismometer"),
    ("What is the smallest prime number?", "2"),
    ("Which bird is a symbol of peace?", "dove"),
    ("What is the currency of the United Kingdom?", "pound"),
    ("Which gas makes up most of Earth's atmosphere?", "nitrogen"),
    ("How many legs does a spider have?", "eight"),
    ("What is the tallest land animal?", "giraffe"),
    ("Which season follows summer in the Northern Hemisphere?", "autumn"),
    ("What do caterpillars turn into?", "butterflies"),
    ("Which planet has prominent rings visible from Earth?", "Saturn"),
    ("What is the freezing point of water in Fahrenheit?", "32"),
    ("Which blood cells carry oxygen?", "red blood cells"),
    ("What is the largest mammal in the world?", "blue whale"),
    ("Which country wrote the Magna Carta in 1215?", "England"),
]


def _simple_qa() -> list[DatasetItem]:
    return [
        _item(
            "simple_qa",
            i,
            question,
            Expected(type="contains", must_contain=[answer]),
            f"Answer must state: {answer}.",
            "handwritten",
        )
        for i, (question, answer) in enumerate(_QA)
    ]


# --- summarization: original paragraphs composed from curated seeds --------
# (topic, sentence 1, sentence 2, key terms a good summary keeps)
_SUMMARIES = [
    ("library", "The town library extended its opening hours to 10 pm on weekdays.",
     "Students welcomed the change because many work part-time jobs during the day.",
     ["library", "hours"]),
    ("garden", "Volunteers planted forty tomato seedlings in the community garden.",
     "The harvest will be shared with the neighbourhood food bank in August.",
     ["garden", "tomato"]),
    ("bus route", "The city added a new bus route connecting the airport to the university.",
     "Buses will run every twenty minutes from early morning until midnight.",
     ["bus", "airport"]),
    ("bakery", "A family bakery famous for sourdough opened a second shop across town.",
     "The owners hired six local bakers to keep up with weekend queues.",
     ["bakery", "sourdough"]),
    ("river cleanup", "More than two hundred residents joined the river cleanup on Saturday.",
     "They collected plastic bottles, tyres, and scrap metal from the banks.",
     ["river", "cleanup"]),
    ("school lab", "The school received funding for a new science laboratory.",
     "It will include microscopes, safety showers, and a small greenhouse.",
     ["school", "laboratory"]),
    ("marathon", "This year's city marathon attracted runners from thirty countries.",
     "Organisers moved the start earlier to avoid the midday heat.",
     ["marathon", "runners"]),
    ("museum", "The history museum unveiled an exhibition of medieval coins.",
     "Many coins were found by farmers ploughing fields near the old fort.",
     ["museum", "coins"]),
    ("solar panels", "The village installed solar panels on the roof of its community hall.",
     "Electricity bills for the hall are expected to fall by half.",
     ["solar", "panels"]),
    ("book club", "The book club chose a mystery novel for its next meeting.",
     "Members will discuss the ending over tea at the community centre.",
     ["book club", "mystery"]),
    ("farmers market", "The farmers market moved to the main square for the winter.",
     "Stallholders say the new spot attracts more morning shoppers.",
     ["market", "square"]),
    ("bridge repair", "Engineers began repairing the old stone bridge over the canal.",
     "Pedestrians can still cross while vehicles use a temporary diversion.",
     ["bridge", "repair"]),
    ("coding club", "A coding club for teenagers started at the youth centre.",
     "Participants will build small games and present them in June.",
     ["coding", "teenagers"]),
    ("beach", "Lifeguards returned to the beach for the summer season.",
     "They reminded swimmers to stay between the red and yellow flags.",
     ["beach", "lifeguards"]),
    ("orchestra", "The youth orchestra performed works by three living composers.",
     "The concert ended with a piece written by a sixteen-year-old violinist.",
     ["orchestra", "concert"]),
    ("recycling", "The council introduced separate bins for food waste this month.",
     "Collected scraps will be turned into compost for local farms.",
     ["recycling", "food waste"]),
    ("train station", "The train station added covered bicycle parking for commuters.",
     "The racks hold eighty bikes and are monitored by cameras.",
     ["station", "bicycle"]),
    ("pottery", "A pottery studio began offering evening classes for beginners.",
     "Students learn to shape clay on a wheel and glaze their own mugs.",
     ["pottery", "classes"]),
    ("wetland", "Conservationists restored a wetland that had been drained for farming.",
     "Within a year, frogs and herons returned to the shallow pools.",
     ["wetland", "restored"]),
    ("bakery van", "The bakery bought an electric van for morning deliveries.",
     "It replaces a diesel van and charges overnight at the shop.",
     ["bakery", "electric van"]),
    ("chess", "The school chess team won the regional championship on tiebreaks.",
     "Their youngest player, aged eleven, won the deciding game.",
     ["chess", "championship"]),
    ("water tower", "Workers repainted the town water tower in bright blue.",
     "A mural of waves now wraps around its base.",
     ["water tower", "painted"]),
    ("night market", "A night market with food stalls opened near the harbour.",
     "Visitors can try dumplings, grilled corn, and mango desserts.",
     ["night market", "food"]),
    ("forest trail", "Rangers marked a new forest trail with wooden signposts.",
     "The loop passes a waterfall and takes about two hours to walk.",
     ["forest", "trail"]),
    ("clinic", "The village clinic hired a second nurse for weekend shifts.",
     "Waiting times for appointments have already dropped noticeably.",
     ["clinic", "nurse"]),
    ("solar boat", "Students built a small boat powered entirely by solar panels.",
     "It crossed the lake in forty minutes during its first test.",
     ["solar", "boat"]),
    ("archive", "The city archive digitised a century of old newspapers.",
     "Residents can now search headlines from home on the archive website.",
     ["archive", "newspapers"]),
    ("beekeepers", "Local beekeepers placed hives on the roof of the town hall.",
     "The honey will be sold to fund flower planting in public parks.",
     ["beekeepers", "hives"]),
    ("skate park", "The new skate park opened with ramps for every skill level.",
     "Free helmets are available at the entrance for younger skaters.",
     ["skate park", "ramps"]),
    ("observatory", "The hilltop observatory hosted a public night for viewing Saturn.",
     "Astronomers explained the rings while visitors queued for the telescope.",
     ["observatory", "Saturn"]),
    ("ferry", "A ferry service resumed between the two harbour towns.",
     "The crossing takes twenty-five minutes and carries foot passengers only.",
     ["ferry", "harbour"]),
    ("workshop", "A repair workshop taught residents to fix broken lamps and chairs.",
     "Organisers hope fewer usable items will end up in landfill.",
     ["repair", "workshop"]),
    ("vineyard", "The vineyard planted a new grape variety suited to dry summers.",
     "The first harvest from these vines is expected in three years.",
     ["vineyard", "grapes"]),
    ("lighthouse", "Volunteers restored the lighthouse lamp room over the winter.",
     "Guided tours will restart when the spring season begins.",
     ["lighthouse", "restored"]),
]


def _summarization() -> list[DatasetItem]:
    items = []
    for i, (topic, first, second, keywords) in enumerate(_SUMMARIES):
        prompt = (
            f"Summarize the following text in one sentence:\n\n{first} {second}"
        )
        items.append(
            _item(
                "summarization",
                i,
                prompt,
                Expected(
                    type="rubric",
                    criteria=[
                        f"One sentence about the {topic}",
                        "Keeps the main fact, adds nothing new",
                    ],
                    keywords=keywords,
                ),
                f"One-sentence summary mentioning {' and '.join(keywords)}.",
                "template",
                offset=1,
            )
        )
    return items


# --- json_extraction: template-composed records with exact expected values --
_NAMES = ["Asha", "Rohan", "Meera", "Kiran", "Priya", "Arjun", "Sana", "Vikram",
          "Nina", "Kabir", "Isha", "Dev", "Tara", "Rahul", "Anaya", "Manav",
          "Reema"]
_CITIES = ["Pune", "Jaipur", "Kochi", "Indore", "Surat", "Nagpur", "Mysuru",
           "Patna", "Bhopal", "Lucknow", "Goa", "Shimla", "Udaipur", "Trichy",
           "Amritsar", "Ranchi", "Varanasi"]
_PRODUCTS = ["notebook", "backpack", "water bottle", "desk lamp", "keyboard",
             "headphones", "umbrella", "wallet", "sunglasses", "yoga mat",
             "coffee mug", "plant pot", "board game", "scarf", "toolbox",
             "sketchbook", "raincoat"]


def _json_extraction() -> list[DatasetItem]:
    items = []
    for i in range(17):
        name, city = _NAMES[i], _CITIES[i]
        age = 21 + (i * 3) % 40
        prompt = (
            f"Extract the name, city, and age from this text and return only "
            f"JSON with keys name, city, age:\n\n"
            f"\"{name} recently moved to {city} for work. "
            f"At {age}, it is {name}'s first job away from home.\""
        )
        items.append(
            _item(
                "json_extraction", i, prompt,
                Expected(type="json", required_keys=["name", "city", "age"],
                         values={"name": name, "city": city, "age": age}),
                "Valid JSON object with exact name, city, and age values.",
                "template", offset=2,
            )
        )
    for j in range(17):
        product = _PRODUCTS[j]
        price = 199 + j * 50
        quantity = 2 + j % 5
        prompt = (
            f"Extract the product, price in rupees, and quantity from this "
            f"order note and return only JSON with keys product, price, "
            f"quantity:\n\n\"Order confirmed: {quantity} x {product} at "
            f"Rs {price} each, delivery on Friday.\""
        )
        items.append(
            _item(
                "json_extraction", 17 + j, prompt,
                Expected(type="json",
                         required_keys=["product", "price", "quantity"],
                         values={"product": product, "price": price,
                                 "quantity": quantity}),
                "Valid JSON object with exact product, price, and quantity.",
                "template", offset=2,
            )
        )
    return items


# --- coding: handwritten tasks, keyword-checked expectations ----------------
_CODING = [
    ("Write a Python function `add` that returns the sum of two numbers.",
     ["def add", "return"]),
    ("Write a Python function `is_even` that returns True for even numbers.",
     ["def is_even", "% 2"]),
    ("Write a Python function `reverse_string` that returns the reversed string.",
     ["def reverse_string", "return"]),
    ("Write a Python function `count_vowels` that counts vowels in a string.",
     ["def count_vowels", "aeiou"]),
    ("Write a Python function `factorial` that computes n! iteratively.",
     ["def factorial", "for"]),
    ("Write a Python function `max_of_list` that returns the largest value without using max().",
     ["def max_of_list", "for"]),
    ("Write a Python function `is_palindrome` that checks if a string reads the same backwards.",
     ["def is_palindrome", "return"]),
    ("Write a Python function `fizzbuzz` that prints numbers 1 to 100 with Fizz/Buzz rules.",
     ["def fizzbuzz", "Fizz", "Buzz"]),
    ("Write a Python function `unique_items` that removes duplicates while preserving order.",
     ["def unique_items", "seen"]),
    ("Write a Python function `word_count` that returns a dict of word frequencies.",
     ["def word_count", "split"]),
    ("Write a Python function `celsius_to_fahrenheit` that converts a temperature.",
     ["def celsius_to_fahrenheit", "9"]),
    ("Write a Python function `gcd` that computes the greatest common divisor.",
     ["def gcd", "while"]),
    ("Write a Python function `flatten` that flattens a list of lists one level deep.",
     ["def flatten", "for"]),
    ("Write a Python function `binary_search` that searches a sorted list.",
     ["def binary_search", "while"]),
    ("Write a Python function `title_case` that capitalizes the first letter of each word.",
     ["def title_case", "split"]),
    ("Write a Python function `sum_digits` that returns the sum of digits of an integer.",
     ["def sum_digits", "% 10"]),
    ("Write a Python function `merge_dicts` that merges two dicts, second winning on conflicts.",
     ["def merge_dicts", "update"]),
    ("Write a Python function `is_prime` that checks primality by trial division.",
     ["def is_prime", "for"]),
    ("Write a Python function `chunk_list` that splits a list into chunks of size n.",
     ["def chunk_list", "range"]),
    ("Write a Python function `average` that returns the mean of a list of numbers.",
     ["def average", "sum", "len"]),
    ("Write a Python function `remove_spaces` that strips all spaces from a string.",
     ["def remove_spaces", "replace"]),
    ("Write a Python function `count_words` that counts words in a sentence.",
     ["def count_words", "split", "len"]),
    ("Write a Python function `square_all` that returns squares using a list comprehension.",
     ["def square_all", "for", "in"]),
    ("Write a Python function `find_index` that returns the index of a value or -1.",
     ["def find_index", "enumerate"]),
    ("Write a Python function `is_anagram` that checks if two strings are anagrams.",
     ["def is_anagram", "sorted"]),
    ("Write a Python function `fibonacci` that returns the first n Fibonacci numbers.",
     ["def fibonacci", "append"]),
    ("Write a Python function `clamp` that limits a value between low and high.",
     ["def clamp", "min", "max"]),
    ("Write a Python function `initials` that returns initials from a full name.",
     ["def initials", "split"]),
    ("Write a Python function `group_by_length` that groups words by their length.",
     ["def group_by_length", "len"]),
    ("Write a Python function `safe_divide` that returns None on division by zero.",
     ["def safe_divide", "ZeroDivisionError"]),
    ("Write a Python function `dedupe_sorted` that removes duplicates from a sorted list.",
     ["def dedupe_sorted", "for"]),
    ("Write a Python function `rotate_left` that rotates a list left by k positions.",
     ["def rotate_left", "%"]),
    ("Write a Python function `parse_csv_line` that splits a CSV line and trims fields.",
     ["def parse_csv_line", "split", "strip"]),
    ("Write a Python function `most_common` that returns the most frequent item in a list.",
     ["def most_common", "Counter"]),
]


def _coding() -> list[DatasetItem]:
    return [
        _item(
            "coding", i, prompt,
            Expected(type="contains", must_contain=keywords),
            "Working Python function matching the specification; "
            f"must include: {', '.join(keywords)}.",
            "handwritten",
        )
        for i, (prompt, keywords) in enumerate(_CODING)
    ]


# --- math_reasoning: template problems, answers computed not typed ---------
def _math_reasoning() -> list[DatasetItem]:
    items = []
    for i in range(12):
        a, b = 13 + i * 7, 6 + i * 3
        items.append(_item(
            "math_reasoning", i,
            f"A shop sells notebooks at Rs {a} each. How much do {b} notebooks cost in rupees?",
            Expected(type="numeric", value=float(a * b), tolerance=0.01),
            f"Correct total: {a * b}.", "template"))
    for i in range(11):
        total, pct = 200 + i * 40, 5 + i * 5
        value = total * pct / 100
        items.append(_item(
            "math_reasoning", 12 + i,
            f"What is {pct}% of {total}?",
            Expected(type="numeric", value=value, tolerance=0.01),
            f"Correct value: {value}.", "template", offset=1))
    for i in range(11):
        speed, hours = 30 + i * 5, 2 + i % 4
        items.append(_item(
            "math_reasoning", 23 + i,
            f"A cyclist rides at {speed} km per hour for {hours} hours. "
            f"How many kilometres does the cyclist cover?",
            Expected(type="numeric", value=float(speed * hours), tolerance=0.01),
            f"Correct distance: {speed * hours} km.", "template", offset=2))
    return items


# --- support_replies: template complaints, rubric + keyword proxy -----------
_SUPPORT = [
    ("My order was supposed to arrive yesterday and it still has not come.",
     ["sorry", "tracking"]),
    ("The app keeps logging me out every time I open it.",
     ["sorry", "update"]),
    ("I was charged twice for the same subscription month.",
     ["sorry", "refund"]),
    ("The headphones I bought stopped working after two days.",
     ["sorry", "replacement"]),
    ("I cannot reset my password; the reset email never arrives.",
     ["sorry", "spam"]),
    ("My delivery arrived with a cracked screen.",
     ["sorry", "replacement"]),
    ("The size I ordered is too small and I want to exchange it.",
     ["exchange", "size"]),
    ("Your website shows an error when I try to check out.",
     ["sorry", "browser"]),
    ("I cancelled my plan but still received a bill.",
     ["sorry", "refund"]),
    ("The courier marked my parcel delivered but I never received it.",
     ["sorry", "investigate"]),
    ("How do I change the delivery address for my order?",
     ["address", "order"]),
    ("The product colour looks different from the photos.",
     ["sorry", "return"]),
    ("I need an invoice copy for my last purchase.",
     ["invoice", "email"]),
    ("The app crashes when I upload a photo.",
     ["sorry", "version"]),
    ("My refund has not reached my account after ten days.",
     ["sorry", "refund", "days"]),
    ("The discount code is not working at checkout.",
     ["code", "expiry"]),
    ("I received the wrong item in my parcel.",
     ["sorry", "correct item"]),
    ("Can I pause my subscription for two months?",
     ["pause", "subscription"]),
    ("The delivery driver could not find my house.",
     ["sorry", "landmark"]),
    ("My account shows an order I did not place.",
     ["sorry", "secure"]),
    ("The shoes squeak loudly when I walk.",
     ["sorry", "exchange"]),
    ("How long does standard delivery take to my city?",
     ["delivery", "days"]),
    ("I want to delete my account and all my data.",
     ["delete", "confirm"]),
    ("The gift wrapping option was missing from my order.",
     ["sorry", "refund"]),
    ("Your support chat disconnected me twice.",
     ["sorry", "help"]),
    ("The battery drains within an hour of full charge.",
     ["sorry", "warranty"]),
    ("I entered the wrong phone number for delivery updates.",
     ["update", "number"]),
    ("The item went on sale a day after I bought it.",
     ["price", "difference"]),
    ("My parcel is stuck at the same hub for a week.",
     ["sorry", "tracking"]),
    ("Can I get a demo before buying the annual plan?",
     ["demo", "schedule"]),
    ("The login page says my account is locked.",
     ["unlock", "verify"]),
    ("I was promised a callback yesterday and nobody called.",
     ["sorry", "callback"]),
    ("The package was left outside in the rain and got wet.",
     ["sorry", "replacement"]),
    ("How do I track my return shipment?",
     ["tracking", "return"]),
]


def _support_replies() -> list[DatasetItem]:
    items = []
    for i, (complaint, keywords) in enumerate(_SUPPORT):
        prompt = (
            "Write a polite customer support reply to this message:\n\n"
            f"\"{complaint}\""
        )
        items.append(_item(
            "support_replies", i, prompt,
            Expected(
                type="rubric",
                criteria=[
                    "Polite and empathetic tone",
                    "Acknowledges the specific problem",
                    "Gives a clear next step",
                ],
                keywords=keywords,
                must_not_contain=["not our problem", "calm down"],
            ),
            "Polite reply acknowledging the issue with a clear next step; "
            f"expected to mention: {', '.join(keywords)}.",
            "template", offset=1))
    return items


def build_items() -> list[DatasetItem]:
    return (
        _simple_qa()
        + _summarization()
        + _json_extraction()
        + _coding()
        + _math_reasoning()
        + _support_replies()
    )


def main() -> None:
    items = build_items()
    with DATASET_PATH.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(item.model_dump_json() + "\n")
    meta = {
        "version": DATASET_VERSION,
        "created": CREATED.isoformat(),
        "size": len(items),
        "by_category": dict(sorted(Counter(i.category for i in items).items())),
        "by_difficulty": dict(
            sorted(Counter(i.difficulty for i in items).items())
        ),
        "by_source": dict(sorted(Counter(i.source for i in items).items())),
        "labelling": (
            "Original items written for this repo: handwritten Q/A and "
            "coding tasks, plus reviewed templates with curated seeds; "
            "arithmetic answers computed by the builder. No external "
            "dataset was copied."
        ),
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(items)} items ({DATASET_VERSION}) to {DATASET_PATH}")


if __name__ == "__main__":
    main()
