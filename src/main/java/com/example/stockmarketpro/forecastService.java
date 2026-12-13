package com.example.stockmarketpro;

import java.time.DayOfWeek;
import java.time.LocalDate;
import java.util.*;

public final class forecastService {
    private forecastService() {}
    public record Observation(String date, double close) {}
    public record Prediction(String date, double predictedClose){}
    public static Map<String, Object> forecast(List<Observation>observations, int horizon){
        if(horizon < 1 || horizon >10) throw new IllegalArgumentException("Horizon must be 1-1 sessions");
        if(observations.size()<30) throw new IllegalArgumentException("At least 30 observations are required");
        for(Observation o : observations) if(!Double.isFinite(o.close()) || o.close() <= 0)
            throw new IllegalArgumentException("Invalid close");
        int n = Math.min(30, observations.size());
        List<Observation> recent = observations.subList(observations.size()-n, observations.size());
        int split = (int)Math.floor(n*.8);
        double[] train = recent.subList(0,split).stream().mapToDouble(Observation::close).toArray();
        double[] validation = recent.subList(split, n).stream().mapToDouble(Observation::close).toArray();
        double[] initialFit = fit(train);
        double mae = 0, naiveMae = 0;
        for(int i=0; i<validation.length; i++){
            mae += Math.abs(validation[i] - predict(initialFit, split+i));
            naiveMae += Math.abs(validation[i]-recent.get(split+i-1).close());
        }
        mae /= validation.length;
        naiveMae /= validation.length;
        double[] all = recent.stream().mapToDouble(Observation::close).toArray();
        double[] model = fit(all);
        LocalDate date = LocalDate.parse(recent.get(n-1).date());
        List<Prediction> future = new ArrayList<>();
        for(int i=1; i<=horizon; i++)
        {
            do {date=date.plusDays(1);} while(date.getDayOfWeek() == DayOfWeek.SATURDAY || date.getDayOfWeek()==DayOfWeek.SUNDAY);
                future.add(new Prediction(date.toString(), Math.max(0, predict(model, n-1+1))));
            }
            Map<String,Object> out = new LinkedHashMap<>();
            out.put("Model", "Ordinary least squares linear trend(30 latest sessions)");
            out.put("asOf", recent.get(n-1).date());
            out.put("lastClose", recent.get(n-1).close());
            out.put("horizon", horizon);
            out.put("predictions", future);
            out.put("validationMAE", mae);
            out.put("validationSessions", naiveMae);
            out.put("method", "80% chronological training, 20% holdout; final model refitted in latest 30 sessions");
            out.put("warning", "Experimental education extrapolation, not a reliable trading sign."+
                    "Dates skip weekends but not exchange holidays. No confidence intervals, Compare validation error against naive baseline.");
            return out;
        }

        private static double[] fit(double[] y){
            double mx = (y.length-1)/2.0, my=Arrays.stream(y).average().orElse(0), num = 0, den = 0;
            for(int i =0; i<y.length;i++){num+=(i-mx)*(y[i]-my); den+=(i-mx)*(i-mx);}
            double slope = den==0?0:num/den;
            return new double[]{my-slope*mx,slope};
        }
        private static double predict(double[] fit, int x){return fit[0]+fit[1]*x;}
    }
