ASPECTS = {

    "Size": [
        "size",
        "fit",
        "small",
        "large",
        "tight",
        "loose"
    ],

    "Fabric": [
        "fabric",
        "material",
        "cloth",
        "cotton",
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


def extract_aspects(review):

    review = review.lower()

    detected_aspects = []

    for aspect, keywords in ASPECTS.items():

        for word in keywords:

            if word in review:

                detected_aspects.append(aspect)

                break

    return detected_aspects


if __name__ == "__main__":

    review = input("Enter Review: ")

    aspects = extract_aspects(review)

    print("\nDetected Aspects:")

    for aspect in aspects:
        print("-", aspect)