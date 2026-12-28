# Predictions

Written before training any student.

**Ranking (test macro-F1): S3 > S4 > S2 > S1**

I think soft labels will beat gold labels, but only by 1 or 2 points. The gold labels are noisy (annotator kappa is 0.53), and many comments can be read two ways.

- **S3 first:** it gets the teacher's top class, how sure it is, and which class is second.
- **S4 second:** it loses which class is second. With 3 classes that is not much, so it should be very close to S3, maybe within the seed std.
- **S2 third:** the teacher learned from the same training rows, so its top class will mostly match gold. It may fix a few bad labels.
- **S1 last:** it only has the noisy gold labels.

I also guess the best T will be 2 or 4, and most of the gain will be in the neutral class.
