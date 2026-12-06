# Bluebird Travel - sources

Demo client pack for the Agent Deployment Factory. All files below are
real public sources. Nothing in this pack was written by hand.

## Docs (GOV.UK guidance, fetched from the GOV.UK Content API)

- 01-passenger-travel-eu.md - https://www.gov.uk/guidance/passenger-travel-to-the-eu-by-air-rail-or-sea
- 02-passenger-consumer-rights-eu.md - https://www.gov.uk/guidance/passenger-consumer-rights-when-travelling-to-the-eu
- 03-foreign-travel-insurance.md - https://www.gov.uk/guidance/foreign-travel-insurance
- 04-driving-in-the-eu.md - https://www.gov.uk/guidance/driving-in-the-eu

## Table (OpenFlights, public airport data)

- airports.csv - 7698 rows - https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat
  Source site: https://openflights.org/data.html

Fetched with: python scripts/fetch_packs.py
