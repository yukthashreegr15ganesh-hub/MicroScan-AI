import re

with open("reports/zenodo_page.html", "r", encoding="utf-8") as f:
    text = f.read()

# License
licenses = set(re.findall(r'https://creativecommons\.org/licenses/[a-zA-Z0-9\.\/-]+', text))
print("License URLs found:", licenses)

# Title
title_m = re.search(r'<title>(.*?)</title>', text, re.IGNORECASE)
if title_m:
    print("Page Title:", title_m.group(1))

# Description snippet
desc_m = re.search(r'name="description" content="(.*?)"', text, re.IGNORECASE)
if desc_m:
    print("Description:", desc_m.group(1)[:400])

# DOI
doi_m = re.search(r'10\.5281/zenodo\.\d+', text)
if doi_m:
    print("DOI:", doi_m.group(0))

# Authors
authors = set(re.findall(r'<meta name="citation_author" content="(.*?)"', text))
print("Citation Authors:", authors)

pub_date = re.search(r'<meta name="citation_publication_date" content="(.*?)"', text)
if pub_date:
    print("Publication Date:", pub_date.group(1))
