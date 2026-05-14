# Real-world Retail Project Report

## Business Question

Where and what kind of restaurant could perform well in Bangalore?

## Method

The opportunity score combines rating quality, vote demand, online-order adoption,
table-booking availability, and lower saturation. Locations needed at least 50 rated
restaurants to avoid unstable rankings.

## Main Recommendation

- Recommended location to investigate first: **Church Street**
- Strong-performing price band: **Luxury**
- Strong common cuisine signal: **American**

## Business Insights

- Areas with both strong ratings and strong vote volume show demand, but the final
  choice should also consider rent, foot traffic, and delivery radius.
- Online ordering is important for scale because it is common across the dataset.
- Table booking is a premium signal, useful for dine-in concepts and higher-cost
  restaurant types.
- Cuisine strategy should balance demand size with rating quality; the best market
  is not always the largest category.

## Visual Files

- `figures/location_opportunity_scores.png`
- `figures/rating_by_price_band.png`
- `figures/cuisine_market_positioning.png`

## Data Output

- `reports/location_opportunity_ranking.csv`
