import re

# Aspect Keywords

ASPECTS = {

    "Size": [
        "size", "fit", "small",
        "large", "tight", "loose"
    ],

    "Fabric": [
        "fabric", "material",
        "cloth", "cotton",
        "polyester"
    ],

    "Comfort": [
        "comfort",
        "comfortable",
        "uncomfortable",
        "soft"
    ],

    "Color": [
        "color",
        "colour",
        "shade"
    ],

    "Design": [
        "design",
        "style",
        "look",
        "appearance"
    ],

    "Quality": [
        "quality",
        "stitching",
        "durable"
    ]
}


# Positive Opinion Words

POSITIVE_WORDS = [

    "good",
    "great",
    "excellent",
    "perfect",
    "comfortable",
    "beautiful",
    "soft",
    "nice",
    "love",
    "amazing",
    "wonderful",
    "best",
    "fantastic"
]


# Negative Opinion Words

NEGATIVE_WORDS = [

    "bad",
    "poor",
    "small",
    "tight",
    "large",
    "uncomfortable",
    "hate",
    "rough",
    "problem",
    "issue",
    "not",
    "worst",
    "disappointed"
]


def get_sentiment(text):

    text = text.lower()

    pos_count = 0
    neg_count = 0

    for word in POSITIVE_WORDS:

        if word in text:
            pos_count += 1

    for word in NEGATIVE_WORDS:

        if word in text:
            neg_count += 1

    if pos_count > neg_count:
        return "Positive"

    elif neg_count > pos_count:
        return "Negative"

    else:
        return "Neutral"


def aspect_sentiment(review):

    review = review.lower()

    # Split on contrast words

    parts = re.split(
        r'\bbut\b|\bhowever\b|\balthough\b',
        review
    )

    results = {}

    for part in parts:

        for aspect, keywords in ASPECTS.items():

            if any(
                keyword in part
                for keyword in keywords
            ):

                sentiment = get_sentiment(part)

                results[aspect] = sentiment

    return results


if __name__ == "__main__":

    review = input("Enter Review: ")

    output = aspect_sentiment(review)

    print("\nAspect Wise Sentiment\n")

    if len(output) == 0:

        print("No aspects detected")

    else:

        for aspect, sentiment in output.items():

            print(
                f"{aspect} -> {sentiment}"
            )