Ranking is everywhere: learning to rank is a fairly specialized area within statistics and information retrieval. This post describes an example of machine-learned hotel search engine.

Expedia is the world’s largest online travel agency (OTA) and powers search results for millions of travel shoppers every day. In this competitive market matching users to hotel inventory is very important since users easily jump from website to website. As such, having the best ranking of hotels for specific users with the best integration of price competitiveness gives an OTA the best chance of winning the sale[1].

<p align="center">
  <img src="https://raw.githubusercontent.com/wiki/jlin-vt/expedia2013/images/expedia1.jpg" width="75%" height="75%"/></p>

To this end, Expedia held a competition in [Kaggle](https://www.kaggle.com/c/expedia-personalized-sort). This competition challenges data scientists to build a model that predicts which hotels a consumer behavior (click or/and book) and ranks hotels to maximize purchases.

To get around this particular machine-learned ranking problem, I'll show a couple of examples of exploratory data analysis (EDA) to gain insight into Expedia data as I walk through the rest of this post.

# What influences to users’ booking decisions?
Expedia provided datasets that include hotel characteristics, location attractiveness and user’s purchase history as well as information on price competitiveness. I kicked off my research by checking what information is highly associated with users’ booking decisions.

<p align="center">
  <img src="https://raw.githubusercontent.com/wiki/jlin-vt/expedia2013/images/expedia2.jpg" width="75%" height="75%"/></p>

Overall, correlations with user responses are quite small. However, we might still try to explore some features to explain the booking behaviors.

<p align="center">
  <img src="https://raw.githubusercontent.com/wiki/jlin-vt/expedia2013/images/corr.png" width="75%" height="75%"/></p>

Let's focus on the feature `prop_location_score2`, which outlines the desirability of the hotel’s location. You probably heard the famous real estate agents' mantra: "*Location, location, location*". This is same in the hotel industry: users are more likely to book a hotel that has a convenient location.

<p align="center">
  <img src="https://raw.githubusercontent.com/wiki/jlin-vt/expedia2013/images/density1.png" width="75%" height="75%"/></p>

But do all users prefer hotels with convenient locations? even for price-sensitive users? Perhaps some users are more concerned about hotel prices so that they would jump from website to website to compare deals for the same hotel.

Indeed, when we looked at information on price competitiveness from other online travel agencies, we found the opposite of story: if Expedia's competitors have a lower price, users are more likely to book a hotel even the hotel's location is undesirable.

<p align="center">
  <img src="https://raw.githubusercontent.com/wiki/jlin-vt/expedia2013/images/density2.png" width="75%" height="75%"/></p>

One more example. Let's find out how the hotel review scores will affect users' booking decisions. Common sense tells us hotels with high review scores are more likely to be booked. As shown in the figure below, I found the effect that I expected to see. A slight drop booking rate for hotels with perfect review scores is understandable, as these types of hotels might be very expensive.

<p align="center">
  <img src="https://raw.githubusercontent.com/wiki/jlin-vt/expedia2013/images/line1.png" width="75%" height="75%"/></p>

However, this trend would be somewhat different by adding other characteristics. Note that users might see listings of hotels in random orders. Therefore, strong position bias exists for random/non-random impressions.

<p align="center">
  <img src="https://raw.githubusercontent.com/wiki/jlin-vt/expedia2013/images/line2.png" width="75%" height="75%"/></p>

# Conclusion
We have found that users' booking decisions are influenced by multiple factors. If we could develop the personalized hotel search for Expedia, we would expect promoted conversion rates. In my [next posts](https://github.com/jlin-vt/expedia2013/wiki/Learning-Personalized-Hotel-Searches-(2)), I’m planning to discuss how machine learning can help improve the relevance of search results.
