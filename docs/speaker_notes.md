# **Presenter Notes: Campus Meal Demand Prediction**

Group 1, Campus Meal Demand ML project. One note per slide, written to be said aloud. The whole talk runs about 8 to 10 minutes.

## **1\. Cover**

Good \[morning/afternoon\]. We are Group 1\. Our project helps a campus kitchen answer one question: how many students will want this meal? Get that right, and the kitchen wastes less food and fewer students go hungry. We will take you through the data, the models and a live app you can try on your own phones.

## **2\. The problem: a kitchen that guesses**

Meals are covered by tuition, so nobody pays at the counter. But the kitchen still has to decide how much to cook before it knows how many students will come. In our simulated data, the kitchen over-cooked about three in four meals and still ran out of food at about one in four. Both cost something: wasted food on one side, hungry students on the other. Our goal is to predict demand so the kitchen can fix both. Say clearly that these figures come from our data.

## **3\. How the project works**

Here is the whole project in six steps. Eric sourced and generated the data. Gift cleaned it. Joseph explored it and made the charts. Farhan built the features. Nelson and Oladiran trained and compared the models. Itunu built and tested the app. Franklin and Nifemi put the story together. We will go through each step quickly, so keep an eye on how each one feeds the next.

## **4\. The data**

We built three years of simulated cafeteria data, one row per meal, about 3,300 rows. Each row records the date, the meal, the weather, calendar flags, how many hostel students were on campus, and how many of them wanted a meal. That last number is what we predict. Why simulated: meals are free at the counter, so there are no sales records to download, and the cafeteria’s own records were not available to us. We used real campus rules such as meal plans and serving times, plus published canteen studies, to make the patterns realistic. Be upfront that it is simulated.

## **5\. Cleaning**

Real data is never perfect, so our data included the usual problems and Gift fixed them. Duplicate rows were removed. Inconsistent labels like rainy and Rainy were standardised. Missing weather and temperature values were filled using similar days, so we did not lose rows. Typos with an extra zero in the demand column were repaired using a rule: meals served plus students turned away must equal meals demanded. Finally, text categories like Monday and Lunch were converted into numbers the models can read.

## **6\. What the data shows**

Before modelling, Joseph looked for patterns. Lunch is the busiest meal at about 7,000 students. Breakfast is around 2,500, because only students on the breakfast meal plan can eat it. Exam weeks add about 10 percent to lunch and supper. Rain cuts demand by around 7 percent. And during semester breaks, demand falls by about 90 percent because most students go home. These patterns tell us what the model has to learn. If asked, the full charts are in the project files.

## **7\. Features**

Models only see the columns we give them, so Farhan gave them a memory. Yesterday’s demand, the same day last week, and the average of the last seven days tell the model what has been happening lately. Calendar flags tell it about exams, holidays and the first week back after a break. One important rule: no cheating. Every feature must be something the kitchen knows before the meal starts. Otherwise the model would look great in testing and be useless in a real kitchen.

## **8\. Models**

Nelson and Oladiran trained four models. Linear Regression is the simple baseline. Random Forest averages 200 decision trees. XGBoost and LightGBM build trees one after another, each one correcting the mistakes of the one before. We trained on 2023 and 2024, then tested on 2025, which the models had never seen. We split by date and not randomly, because in real life you predict the future from the past.

## **9\. Results**

This chart shows the average miss in meals, so shorter bars are better. The kitchen’s current guess misses by about 680 meals. Linear Regression improves on that, and the tree-based models do far better. XGBoost is the best, missing by about 120 meals, which is 82 percent less error than the kitchen’s guess. That is our headline result. Before presenting, check that these numbers match the final results tables.

## **10\. The app**

Itunu turned the best model into a web app. You pick the date, meal, weather and calendar details, and it instantly tells the kitchen how many meals to cook. If the kitchen types in its own plan, the app shows whether that means waste or a shortage. It handles bad inputs safely, and 38 automated tests check that. Demo, about 30 seconds: open the live app, set a Tuesday lunch, then tick Semester break to show the greyed-out options and the drop in the prediction.

## **11\. Limits and next steps**

We want to be honest about the limits. The data is simulated, and the share of students on the breakfast plan is an assumption. The model predicts total meals, not individual dishes. Next steps are to train on real cafeteria records, forecast each dish, and retrain every semester as eating habits change. If asked whether the results would hold on real data: the method would, but the exact numbers would need to be re-measured.

## **12\. Try it yourself**

Scan the QR code to open the live app on your phone and try your own meal. Thank the audience, introduce the team by name, and invite questions. Before presenting, open the app a few minutes early so it is awake, and keep the link written on the slide in case anyone cannot scan.

