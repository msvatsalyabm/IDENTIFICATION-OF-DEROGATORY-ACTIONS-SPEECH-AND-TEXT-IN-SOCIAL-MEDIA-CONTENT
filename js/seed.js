/* seed.js — tiny STARTER datasets so every model can be trained on day one.
 * They are deliberately small and generic. Replace them with your own collected data
 * (Train tab -> upload CSV / add rows) and press "Train" again.
 */
(function (G) {
  const DDA = (G.DDA = G.DDA || {});
  const N = "neutral", D = "derogatory";

  const text = [
    ["You are wonderful", N], ["Thank you for helping me", N], ["Have a nice day", N],
    ["That was very helpful", N], ["I appreciate your work", N], ["Good job on the project", N],
    ["Great video, I learned a lot", N], ["See you at the meeting tomorrow", N],
    ["This recipe turned out delicious", N], ["Congratulations on the new job", N],
    ["I disagree, but I see your point", N], ["Could you share the link please", N],
    ["The weather is lovely today", N], ["Happy birthday, hope it is a great one", N],
    ["Let's meet for coffee this weekend", N], ["Nice work, keep it up", N],
    ["I am so proud of the team", N], ["What time does the class start", N],
    ["Thanks for the feedback", N], ["That movie was really fun", N],
    ["You are stupid", D], ["You are an idiot", D], ["I hate you", D], ["You are useless", D],
    ["You are disgusting", D], ["Nobody likes you", D], ["What a pathetic loser", D],
    ["You are such a moron", D], ["Shut up, you worthless fool", D], ["Everyone thinks you are a joke", D],
    ["You are the dumbest person I know", D], ["Get lost, nobody wants you here", D],
    ["You are a complete failure", D], ["Only an idiot would say that", D],
    ["You are so ugly and stupid", D], ["Go away you creep", D], ["You are trash and always will be", D],
    ["What a stupid thing to say", D], ["You disgust me", D], ["You are a total waste of space", D],
  ];

  const speech = [
    ["Hi everyone, welcome back to the channel", N], ["Today we are going to cook pasta", N],
    ["Thank you so much for watching", N], ["Let me show you how this works", N],
    ["I think that is a really good idea", N], ["Please remember to like and subscribe", N],
    ["We will start with the first step", N], ["That was a great game last night", N],
    ["Can you pass me the salt", N], ["I will see you all in the next video", N],
    ["The results look promising so far", N], ["Let's take a short break", N],
    ["You did an amazing job today", N], ["I am not sure I agree with that", N],
    ["Okay, now let's move on to the next topic", N],
    ["You are such an idiot", D], ["Shut up you stupid fool", D], ["Nobody likes you, you loser", D],
    ["You are pathetic and worthless", D], ["Get out of here you moron", D],
    ["What a dumb thing to say, you idiot", D], ["You are a disgusting creep", D],
    ["I hate you, you are useless", D], ["Everybody laughs at you, you total loser", D],
    ["You are a complete waste of space", D], ["Only a stupid person would do that", D],
    ["Go away, nobody wants you here", D], ["You are the dumbest person alive", D],
    ["What a pathetic joke you are", D], ["You are trash and you know it", D],
  ];

  DDA.SEED = { text, speech };
})(typeof window !== "undefined" ? window : globalThis);
