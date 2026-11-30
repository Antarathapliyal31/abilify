"""Starter dictionary of common first names for PII redaction.

Used by redaction.py as a third PERSON detector (alongside spaCy NER and the
"my daughter X" context rule) so bare lowercase names like "aisha is 18" are
caught even with no naming phrase. Covers common US, South Asian, Arabic,
East Asian, Hispanic and European names.

Deliberately EXCLUDES names that are also ordinary English words or places
(will, grace, hope, may, june, mark, bill, rose, san francisco/diego ...),
since redacting those would mangle normal questions. Extend as needed;
a production system would use a much larger, curated multilingual list.
"""

COMMON_FIRST_NAMES: frozenset[str] = frozenset({
    "aarav", "aarti", "abdul", "abdullah", "abhishek", "abigail", "adam", "adeel",
    "adil", "aditi", "aditya", "adrian", "ahmad", "ahmed", "aisha", "akash", "akhil",
    "akira", "alan", "albert", "alejandro", "alex", "alexander", "alexandra", "ali",
    "alicia", "alina", "alisha", "alyssa", "amal", "aman", "amanda", "amar", "amina",
    "amir", "amit", "amita", "amna", "amy", "ana", "anand", "ananya", "anderson",
    "andrea", "andres", "andrew", "angela", "anika", "anil", "anita", "anjali",
    "ankit", "ankita", "anna", "anne", "anthony", "antonio", "anu", "anupam", "anusha",
    "aparna", "archana", "arif", "arjun", "arnav", "arun", "aruna", "aryan", "asha",
    "ashish", "ashok", "asif", "ayaan", "ayesha", "aziz", "barbara", "benjamin",
    "bharat", "bhavana", "bilal", "brandon", "brian", "brittany", "bushra", "camila",
    "carlos", "carmen", "catherine", "chandra", "chen", "cheng", "chetan", "chloe",
    "christina", "christopher", "claudia", "daniel", "daniela", "david", "deepa",
    "deepak", "deepika", "devi", "dhruv", "diana", "dinesh", "divya", "dmitri",
    "eduardo", "elena", "elizabeth", "emily", "emma", "eric", "esperanza", "esther",
    "ethan", "fahad", "faisal", "farah", "farhan", "fatima", "fatma", "fernando",
    "gabriel", "gabriela", "gaurav", "gita", "gopal", "gustavo", "hamza", "hana",
    "hannah", "haruto", "hassan", "heather", "hiba", "hina", "hiroshi", "hussain",
    "ibrahim", "imran", "irfan", "isabella", "ishaan", "ishita", "jacob", "jamal",
    "jasmine", "jason", "javier", "jayesh", "jennifer", "jessica", "jin", "jorge",
    "jose", "joseph", "joshua", "juan", "julia", "kabir", "kamal", "karan", "karthik",
    "kavita", "kavya", "kenji", "kevin", "khadija", "khalid", "kiran", "krishna",
    "kumar", "kunal", "lakshmi", "laura", "lauren", "layla", "leila", "linda", "lucia",
    "luis", "madhu", "mahesh", "manish", "manoj", "maria", "mariam", "marisol",
    "marta", "matthew", "maya", "meena", "megha", "mehmet", "melissa", "michael",
    "michelle", "mihir", "ming", "mohammad", "mohammed", "mohan", "monica", "muhammad",
    "mukesh", "mustafa", "nadia", "naveen", "neha", "nikhil", "nisha", "nitin", "noor",
    "nora", "nurul", "olga", "omar", "pablo", "pallavi", "pankaj", "parth", "patricia",
    "pooja", "prakash", "pranav", "prasad", "pratik", "preeti", "priya", "priyanka",
    "qasim", "rachel", "rahul", "raj", "rajesh", "rakesh", "ramesh", "rani", "rashid",
    "ravi", "reena", "rehan", "rekha", "riya", "robert", "rohan", "rohit", "rosa",
    "rubina", "rupal", "sachin", "sahil", "saira", "sakura", "salma", "sameer",
    "samir", "sana", "sandeep", "sangeeta", "sanjay", "santosh", "sara", "sarah",
    "satish", "seema", "sergei", "shabnam", "shahid", "shanti", "sharma", "shilpa",
    "shivani", "shreya", "shruti", "siddharth", "sneha", "sofia", "sonia", "sophia",
    "stephanie", "sudha", "sumit", "sunil", "sunita", "suresh", "swati", "tanvi",
    "tanya", "tariq", "tejas", "thomas", "tiffany", "tomas", "tuan", "uday", "usha",
    "valentina", "varun", "vijay", "vikram", "vinay", "vinod", "vishal", "vivek",
    "wei", "william", "xiaoming", "xin", "yan", "yash", "yasmin", "yogesh", "yousef",
    "yuki", "yusuf", "zainab", "zara", "zeynep", "zoya",
})
