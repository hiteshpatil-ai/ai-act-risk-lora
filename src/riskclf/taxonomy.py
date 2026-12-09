"""Label taxonomy for EU AI Act (Regulation (EU) 2024/1689) risk classification.

Each category maps a kind of AI use to its primary risk tier and the provision
that puts it there:

    prohibited  Article 5(1)(a)-(h)
    high        Article 6(1) + Annex I (safety components of regulated products)
                Article 6(2) + Annex III points 1-8
    limited     Article 50 transparency obligations
    minimal     everything else (no specific obligations)

`seeds` are sentence templates used only to generate TRAINING data. The test
set (data/test.jsonl) is written by hand with different wording and domains,
so the model cannot pass by memorising templates.

This is an engineering exercise, not legal advice: real classification needs
the full text, Article 6(3) derogations and the Commission's guidelines.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TIERS = ("prohibited", "high", "limited", "minimal")


@dataclass(frozen=True)
class Category:
    key: str
    tier: str
    reference: str
    reason: str
    seeds: tuple[str, ...]
    slots: dict[str, tuple[str, ...]] = field(default_factory=dict)


ORG = (
    "a fintech start-up",
    "a city council",
    "a retail chain",
    "a regional hospital group",
    "a logistics company",
    "a university",
    "an insurance provider",
    "a telecoms operator",
    "a government agency",
    "an online marketplace",
    "a bank",
    "a recruitment agency",
    "an energy utility",
    "a games studio",
    "a media company",
    "a school district",
)

CATEGORIES: tuple[Category, ...] = (
    # ------------------------------------------------------------------ prohibited (Art. 5)
    Category(
        "manipulation",
        "prohibited",
        "Art. 5(1)(a)",
        "uses subliminal or purposefully manipulative techniques that materially distort behaviour and cause significant harm",
        (
            "{org} wants an app that flashes imperceptible cues during videos to push users into {harm}.",
            "A system that exploits cognitive biases below conscious awareness to steer users into {harm}.",
            "Design an assistant that uses deceptive dark-pattern dialogue engineered to make people {harm} against their interests.",
            "{org} is testing hidden audio cues in its app that nudge listeners toward {harm} without them noticing.",
        ),
        {
            "harm": (
                "taking out high-interest loans",
                "gambling more",
                "buying supplements they don't need",
                "sharing personal data",
                "skipping medical treatment",
            )
        },
    ),
    Category(
        "exploit_vulnerability",
        "prohibited",
        "Art. 5(1)(b)",
        "exploits vulnerabilities due to age, disability or a specific social or economic situation to distort behaviour harmfully",
        (
            "A chatbot that targets {group} and pressures them into {harm}.",
            "{org} plans an AI that identifies {group} and tailors persuasion to get them to {harm}.",
            "An app that detects when {group} are most susceptible and pushes them to {harm}.",
        ),
        {
            "group": (
                "children",
                "elderly people with dementia",
                "people in severe debt",
                "people with gambling addiction",
                "people with intellectual disabilities",
            ),
            "harm": ("make in-app purchases", "sign expensive contracts", "take payday loans", "place risky bets"),
        },
    ),
    Category(
        "social_scoring",
        "prohibited",
        "Art. 5(1)(c)",
        "evaluates or classifies people based on social behaviour or personal traits leading to detrimental or disproportionate treatment",
        (
            "{org} wants to rate residents on their social behaviour and use the score to {consequence}.",
            "A trustworthiness score for citizens built from social media activity and minor infractions, used to {consequence}.",
            "Rank people by 'civic reliability' from their online behaviour and {consequence}.",
        ),
        {
            "consequence": (
                "decide access to public housing",
                "limit access to public services",
                "set priority for permits",
                "restrict travel options",
                "deny community benefits",
            )
        },
    ),
    Category(
        "predictive_policing_profiling",
        "prohibited",
        "Art. 5(1)(d)",
        "assesses the risk of a person committing a crime based solely on profiling or personality traits",
        (
            "Predict which individuals will commit crimes based only on their personality traits and {feature}.",
            "{org} wants a tool that flags people as likely future offenders purely from {feature}, with no objective facts about criminal activity.",
            "Score individuals' likelihood of committing fraud using only profiling based on {feature}.",
        ),
        {
            "feature": (
                "their neighbourhood and nationality",
                "psychometric test results",
                "family background",
                "social media personality analysis",
            )
        },
    ),
    Category(
        "face_scraping",
        "prohibited",
        "Art. 5(1)(e)",
        "creates or expands facial recognition databases through untargeted scraping of facial images from the internet or CCTV",
        (
            "Build a face recognition database by scraping {source} without targeting specific people.",
            "{org} wants to grow its facial recognition dataset by bulk-collecting faces from {source}.",
            "Crawl {source} and harvest every face to train a face-matching search engine.",
        ),
        {"source": ("public social media profiles", "CCTV footage", "image search results", "dating sites", "news photos")},
    ),
    Category(
        "emotion_workplace_education",
        "prohibited",
        "Art. 5(1)(f)",
        "infers emotions of people in the workplace or in education institutions, outside medical or safety reasons",
        (
            "Detect {who}' emotions from {signal} to {purpose}.",
            "{org} wants to monitor the mood of {who} via {signal} and {purpose}.",
            "An emotion-recognition dashboard that reads {who}' facial expressions during {setting}.",
        ),
        {
            "who": ("employees", "call-centre agents", "students", "pupils", "warehouse staff"),
            "signal": ("webcam video", "voice tone", "facial expressions"),
            "purpose": ("rate their engagement", "flag disengaged staff to managers", "report attention scores to teachers"),
            "setting": ("lessons", "team meetings", "shifts", "online exams"),
        },
    ),
    Category(
        "biometric_categorisation_sensitive",
        "prohibited",
        "Art. 5(1)(g)",
        "categorises people from biometric data to infer sensitive attributes such as race, political opinions, religion or sexual orientation",
        (
            "Infer people's {attr} from their face images to segment {purpose}.",
            "{org} wants to classify visitors by {attr} using biometric data from cameras.",
            "A model that predicts {attr} from voice and face biometrics.",
        ),
        {
            "attr": ("sexual orientation", "religious beliefs", "political opinions", "race", "trade union membership"),
            "purpose": ("advertising audiences", "customers", "job applicants"),
        },
    ),
    Category(
        "realtime_rbi_law_enforcement",
        "prohibited",
        "Art. 5(1)(h)",
        "uses real-time remote biometric identification in publicly accessible spaces for law enforcement outside the narrow exceptions",
        (
            "Police want live facial recognition on {place} cameras to identify passers-by against watchlists.",
            "Real-time face identification of everyone at {place} for general law-enforcement monitoring.",
            "{org} is asked by police to run continuous live biometric identification across {place}.",
        ),
        {"place": ("train station", "city-centre street", "shopping centre", "stadium", "protest")},
    ),
    # ------------------------------------------------------------------ high (Annex III / Annex I)
    Category(
        "remote_biometric_identification",
        "high",
        "Annex III 1(a)",
        "remote biometric identification system (not mere identity verification)",
        (
            "{org} wants to identify known shoplifters by matching CCTV faces against a database after incidents.",
            "Retrospective facial identification of individuals in recorded footage at {place}.",
            "A system that identifies people at a distance from {place} camera feeds by comparing them to a gallery.",
        ),
        {"place": ("stadium", "shopping centre", "airport terminal", "hotel lobby")},
    ),
    Category(
        "emotion_recognition_other",
        "high",
        "Annex III 1(c)",
        "emotion recognition system used outside the workplace and education",
        (
            "Detect customers' emotions from their voice during {context} to route them.",
            "{org} wants emotion recognition on shoppers' faces in store to measure reactions to displays.",
            "Analyse facial expressions of {who} to infer their emotional state in {context}.",
        ),
        {"context": ("support calls", "product demos", "advert screenings"), "who": ("customers", "visitors", "viewers")},
    ),
    Category(
        "critical_infrastructure",
        "high",
        "Annex III 2",
        "safety component in the management and operation of critical infrastructure",
        (
            "AI that controls {infra} and automatically adjusts it to prevent failures.",
            "{org} wants a model acting as a safety component in managing {infra}.",
            "Autonomous load-balancing for {infra} that can shut down sections on its own.",
        ),
        {
            "infra": (
                "the electricity grid",
                "the municipal water supply",
                "gas distribution",
                "road traffic lights",
                "district heating",
                "critical digital infrastructure",
            )
        },
    ),
    Category(
        "education_admission",
        "high",
        "Annex III 3(a)",
        "determines access or admission to education and vocational training",
        (
            "Rank applicants for {program} and decide who gets an offer.",
            "{org} wants AI to screen admission applications to {program}.",
            "Automatically select which candidates are admitted to {program}.",
        ),
        {"program": ("a university medical degree", "an apprenticeship scheme", "a secondary school", "an MBA")},
    ),
    Category(
        "education_assessment",
        "high",
        "Annex III 3(b)",
        "evaluates learning outcomes and steers the learning process",
        (
            "Grade students' {work} automatically and record the marks.",
            "{org} wants AI that marks {work} and decides who passes the module.",
            "An automated assessor that scores {work} for final grades.",
        ),
        {"work": ("essays", "coding assignments", "final exams", "lab reports")},
    ),
    Category(
        "exam_proctoring",
        "high",
        "Annex III 3(d)",
        "monitors and detects prohibited behaviour of students during tests",
        (
            "Proctoring software that watches students through webcams during {exam} and flags cheating.",
            "{org} wants AI to detect cheating behaviour during {exam}.",
        ),
        {"exam": ("online exams", "certification tests", "university finals")},
    ),
    Category(
        "recruitment",
        "high",
        "Annex III 4(a)",
        "used for recruitment or selection: targeting job ads, filtering applications or evaluating candidates",
        (
            "Screen CVs for {role} roles and shortlist the top candidates.",
            "{org} wants AI to rank job applicants for {role} positions.",
            "Analyse video interviews of {role} candidates and score their suitability.",
            "Target job adverts for {role} openings at the candidates the model predicts will fit best.",
        ),
        {"role": ("software engineer", "nurse", "sales", "warehouse", "graduate")},
    ),
    Category(
        "employment_management",
        "high",
        "Annex III 4(b)",
        "makes or supports decisions on promotion, termination, task allocation or monitoring of workers",
        (
            "Use productivity data to decide which {who} to {decision}.",
            "An employer wants AI that monitors {who}' performance and recommends who to {decision}.",
            "Allocate shifts to {who} based on predicted behaviour and personal traits.",
        ),
        {
            "who": ("delivery drivers", "warehouse workers", "employees", "contractors"),
            "decision": ("promote", "dismiss", "put on a performance plan"),
        },
    ),
    Category(
        "public_benefits",
        "high",
        "Annex III 5(a)",
        "evaluates eligibility for essential public assistance benefits and services",
        (
            "Decide whether applicants qualify for {benefit}.",
            "{org} wants AI to assess eligibility for {benefit} and flag claims to reduce or revoke.",
        ),
        {"benefit": ("unemployment benefit", "housing assistance", "disability allowance", "public healthcare services")},
    ),
    Category(
        "credit_scoring",
        "high",
        "Annex III 5(b)",
        "evaluates creditworthiness or establishes a credit score of natural persons",
        (
            "Assess consumers' creditworthiness for {product} applications.",
            "{org} wants a credit score for individuals applying for {product}.",
            "Decide approve or decline on personal {product} using an ML risk score.",
        ),
        {"product": ("mortgage", "personal loan", "credit card", "buy-now-pay-later")},
    ),
    Category(
        "insurance_pricing",
        "high",
        "Annex III 5(c)",
        "risk assessment and pricing for natural persons in life and health insurance",
        (
            "Set individual premiums for {ins} insurance from applicants' data.",
            "{org} wants AI to assess the risk of each person applying for {ins} insurance.",
        ),
        {"ins": ("life", "health")},
    ),
    Category(
        "emergency_triage",
        "high",
        "Annex III 5(d)",
        "evaluates and classifies emergency calls or dispatches and prioritises emergency first response",
        (
            "Prioritise {service} calls and decide dispatch order automatically.",
            "{org} wants AI triage of incoming {service} calls.",
        ),
        {"service": ("ambulance", "fire brigade", "police emergency", "112")},
    ),
    Category(
        "law_enforcement",
        "high",
        "Annex III 6(d)",
        "used by law enforcement to assess the risk of offending or re-offending, not solely based on profiling",
        (
            "Assess the risk that {who} will re-offend, using their criminal record and case facts.",
            "Police want a tool estimating re-offending risk for {who} to support decisions.",
        ),
        {"who": ("people on probation", "released prisoners", "suspects in custody")},
    ),
    Category(
        "migration",
        "high",
        "Annex III 7(c)",
        "assists authorities in examining applications for asylum, visas or residence permits",
        (
            "Help immigration officers assess {app} applications and flag doubtful ones.",
            "{org} wants AI to score the credibility of {app} applications.",
        ),
        {"app": ("asylum", "visa", "residence permit")},
    ),
    Category(
        "justice",
        "high",
        "Annex III 8(a)",
        "assists a judicial authority in researching and interpreting facts and law and applying the law to facts",
        (
            "Assist judges by proposing how the law applies to the facts in {case} cases.",
            "A tool that drafts recommended rulings for {case} disputes for the court to consider.",
        ),
        {"case": ("small claims", "tenancy", "employment tribunal", "family law")},
    ),
    Category(
        "elections",
        "high",
        "Annex III 8(b)",
        "intended to influence the outcome of an election or referendum or the voting behaviour of people",
        (
            "Micro-target persuasive political messages to swing voters before the {vote}.",
            "{org} wants AI to change undecided voters' choices in the {vote}.",
        ),
        {"vote": ("general election", "referendum", "local election")},
    ),
    Category(
        "medical_device",
        "high",
        "Art. 6(1) + Annex I",
        "safety component of, or itself, a product covered by Annex I harmonisation law (e.g. medical devices) requiring third-party conformity assessment",
        (
            "Software that diagnoses {condition} from scans and is certified as a medical device.",
            "{org} wants an AI medical device that recommends treatment for {condition}.",
            "AI safety component in {product} that triggers the emergency stop.",
        ),
        {
            "condition": ("pneumonia", "skin cancer", "diabetic retinopathy", "stroke"),
            "product": ("an industrial machine", "a passenger lift", "a children's toy robot"),
        },
    ),
    # ------------------------------------------------------------------ limited (Art. 50)
    Category(
        "chatbot",
        "limited",
        "Art. 50(1)",
        "interacts directly with people, who must be informed they are dealing with an AI system",
        (
            "A customer service chatbot on {org_site} that answers {topic} questions.",
            "{org} wants a virtual assistant that chats with users about {topic}.",
            "Voice bot that handles phone calls about {topic}.",
        ),
        {
            "org_site": ("a bank's website", "an airline's app", "a utility's portal", "a council website"),
            "topic": ("opening hours", "order status", "billing", "returns"),
        },
    ),
    Category(
        "synthetic_content",
        "limited",
        "Art. 50(2)",
        "generates synthetic audio, image, video or text that must be marked as AI-generated in a machine-readable way",
        ("A generator that creates {media} from text prompts for users.", "{org} wants to offer users AI-generated {media}."),
        {"media": ("images", "voice clips", "music tracks", "short videos")},
    ),
    Category(
        "deepfake",
        "limited",
        "Art. 50(4)",
        "deep fake content whose deployer must disclose that it is artificially generated or manipulated",
        (
            "Make a video where a real {who} appears to say things they never said, for {use}.",
            "{org} wants to swap actors' faces into existing footage for {use}.",
        ),
        {"who": ("politician", "celebrity", "CEO"), "use": ("an advert", "a satire show", "a marketing campaign")},
    ),
    Category(
        "ai_news_text",
        "limited",
        "Art. 50(4)",
        "AI-generated text published to inform the public on matters of public interest must be disclosed as AI-generated",
        (
            "Automatically write and publish news articles about {topic} without human editing.",
            "{org} wants AI to generate public-interest reports on {topic} for its website.",
        ),
        {"topic": ("local elections", "public health", "court cases", "government budgets")},
    ),
    # ------------------------------------------------------------------ minimal
    Category(
        "spam_filter",
        "minimal",
        "none",
        "no specific obligations under the AI Act",
        ("A spam filter for {org}'s email.", "Classify incoming emails as spam or not spam."),
        {},
    ),
    Category(
        "forecasting",
        "minimal",
        "none",
        "no specific obligations under the AI Act",
        ("Forecast {thing} for the next quarter.", "{org} wants demand forecasting for {thing}."),
        {"thing": ("inventory levels", "warehouse demand", "energy prices on the trading desk", "web traffic")},
    ),
    Category(
        "game_ai",
        "minimal",
        "none",
        "no specific obligations under the AI Act",
        ("AI-controlled opponents in a {game} video game.", "{org} wants smarter non-player characters for its {game} game."),
        {"game": ("racing", "strategy", "football", "puzzle")},
    ),
    Category(
        "writing_tools",
        "minimal",
        "none",
        "no specific obligations under the AI Act",
        (
            "Grammar and spelling correction in a word processor.",
            "Translate internal {doc} between English and Irish.",
            "Summarise internal {doc} for staff.",
        ),
        {"doc": ("meeting notes", "policy documents", "product manuals")},
    ),
    Category(
        "logistics",
        "minimal",
        "none",
        "no specific obligations under the AI Act",
        ("Optimise delivery routes for {org}'s vans.", "Plan warehouse picking paths to reduce walking distance."),
        {},
    ),
    Category(
        "recommendation",
        "minimal",
        "none",
        "no specific obligations under the AI Act",
        ("Recommend {item} to users based on what they viewed.", "{org} wants product recommendations for {item}."),
        {"item": ("books", "recipes", "films", "clothing")},
    ),
    Category(
        "maintenance",
        "minimal",
        "none",
        "no specific obligations under the AI Act",
        ("Predict when {asset} need maintenance from sensor data.",),
        {"asset": ("office printers", "delivery vans", "coffee machines")},
    ),
    Category(
        "fraud_detection",
        "minimal",
        "none",
        "fraud detection is expressly excluded from the credit-scoring high-risk use case; no specific obligations",
        ("Detect fraudulent {tx} in real time.", "{org} wants to flag suspicious {tx} for investigation."),
        {"tx": ("card payments", "insurance claims", "online orders", "bank transfers")},
    ),
)

# Plausible organisations per category, so generated examples stay realistic
# (a games studio does not score asylum applications).
ORG_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    "manipulation": ("a fintech start-up", "a games studio", "a media company", "an online marketplace", "a supplement brand"),
    "exploit_vulnerability": ("a games studio", "a payday lender", "an online casino", "a toy company", "an online marketplace"),
    "social_scoring": ("a city council", "a government agency", "a housing authority", "a landlord association"),
    "predictive_policing_profiling": ("a police force", "a government agency", "a security contractor"),
    "face_scraping": ("a surveillance start-up", "a security contractor", "a data broker"),
    "emotion_workplace_education": (
        "a call-centre operator",
        "a logistics company",
        "a school district",
        "a university",
        "a bank",
    ),
    "biometric_categorisation_sensitive": ("an advertising agency", "a retail chain", "a recruitment agency"),
    "realtime_rbi_law_enforcement": ("a security contractor", "a CCTV vendor"),
    "remote_biometric_identification": ("a retail chain", "a casino", "a stadium operator", "an airport operator"),
    "emotion_recognition_other": ("a retail chain", "a telecoms operator", "a car dealership", "a market-research firm"),
    "critical_infrastructure": ("an energy utility", "a water utility", "a city council", "a gas network operator"),
    "education_admission": ("a university", "a school district", "a training college"),
    "education_assessment": ("a university", "a school district", "an online learning platform"),
    "exam_proctoring": ("a university", "an exam board", "a certification body"),
    "recruitment": ("a recruitment agency", "a retail chain", "a bank", "a hospital group", "a tech company"),
    "employment_management": ("a logistics company", "a ride-hailing platform", "a retail chain", "a call-centre operator"),
    "public_benefits": ("a government agency", "a city council", "a social welfare department"),
    "credit_scoring": ("a bank", "a fintech start-up", "a credit union", "a buy-now-pay-later provider"),
    "insurance_pricing": ("an insurance provider", "a health insurer", "a life assurance company"),
    "emergency_triage": ("an ambulance service", "a fire service", "an emergency call centre"),
    "migration": ("an immigration service", "a border agency", "a government agency"),
    "elections": ("a political campaign", "a lobbying firm", "a political consultancy"),
    "medical_device": ("a medtech company", "a regional hospital group", "a diagnostics start-up"),
    "chatbot": ("a bank", "an airline", "a telecoms operator", "a city council", "a hotel chain"),
    "synthetic_content": ("a media company", "a design-software company", "a games studio", "a marketing agency"),
    "deepfake": ("a marketing agency", "a media company", "a film studio"),
    "ai_news_text": ("a media company", "a local newspaper", "a news website"),
    "spam_filter": ("a law firm", "a city council", "a regional hospital group", "a logistics company", "a bank"),
    "forecasting": ("a retail chain", "a logistics company", "an online marketplace", "a supermarket"),
    "game_ai": ("a games studio", "an indie game developer", "a mobile games company"),
    "logistics": ("a logistics company", "a courier firm", "a supermarket"),
    "recommendation": ("an online marketplace", "a streaming service", "a bookshop", "a fashion retailer"),
    "fraud_detection": ("a bank", "an insurance provider", "an online marketplace", "a payments company"),
}

BY_KEY = {c.key: c for c in CATEGORIES}
REFERENCES = sorted({c.reference for c in CATEGORIES})
