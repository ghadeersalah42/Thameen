"""One-off: Kaggle listings -> one inbox file with no names, phones, e-mails, titles or descriptions.

Run from a folder holding real-estate-listings/a.zip (waddahali/real-estate-listings) and
egyptian-real-estate-listings/a.zip (hassankhaled21/egyptian-real-estate-listings): python import_kaggle.py OUT.csv
The archives contain agents' contact details: delete them afterwards.
"""
import zipfile,numpy as np,pandas as pd,sys
OUT=sys.argv[1]
T={"New Cairo City":"القاهرة الجديدة","Sheikh Zayed City":"الشيخ زايد","6 October City":"6 أكتوبر","Hurghada":"الغردقة","Madinaty":"مدينتي","Hay El Maadi":"المعادي","Mostakbal City - Future City":"مدينة المستقبل","New Capital City":"العاصمة الإدارية الجديدة","Shorouk City":"الشروق","Zamalek":"الزمالك","Al Ain Al Sokhna":"العين السخنة","Sidi Abdel Rahman":"الساحل الشمالي","Ras Al Hekma":"الساحل الشمالي","Qesm Marsa Matrouh":"الساحل الشمالي","Qesm Ad Dabaah":"الساحل الشمالي","Sidi Heneish":"الساحل الشمالي","North Coast Resorts":"الساحل الشمالي","Hacienda":"الساحل الشمالي","Markaz Al Hamam":"الساحل الشمالي","Al Alamein":"العلمين الجديدة","Mokattam":"المقطم","Nasr City":"مدينة نصر","New Heliopolis":"هليوبوليس الجديدة","El Nozha":"النزهة","Heliopolis - Masr El Gedida":"مصر الجديدة","Mohandessin":"المهندسين","Dokki":"الدقي","Hadayek El Ahram":"حدائق الأهرام","Noor City":"مدينة نور","Badr City":"بدر","Hay El Haram":"الهرم","Al Agouza":"العجوزة","New Obour City":"العبور الجديدة","Obour City":"العبور","Garden City":"جاردن سيتي","Hay Masr El Kadima":"مصر القديمة","Downtown":"وسط البلد","10th of Ramadan City":"العاشر من رمضان","Ras Sedr":"رأس سدر","Hay Sharq":"الإسكندرية","Alexandria Compounds":"الإسكندرية","Hay Wasat":"الإسكندرية","Hay Awal El Montazah":"الإسكندرية","Hay Than El Montazah":"الإسكندرية","Hay Al Amereyah":"الإسكندرية","Hay Al Agami":"الإسكندرية","Hay El Gomrok":"الإسكندرية"}
K={"Apartment":"شقة","Villa":"فيلا","iVilla":"فيلا","Townhouse":"تاون هاوس","Chalet":"شاليه","Duplex":"دوبلكس","Twin House":"توين هاوس","Penthouse":"بنتهاوس","Roof":"روف","Hotel Apartment":"شقة فندقية"}
a=pd.read_csv(zipfile.ZipFile("real-estate-listings/a.zip").open("propertyfinder.csv"),low_memory=False,usecols="listing_id internal_id category property_type price_egp location_full town lat lon bedrooms bathrooms area_value furnished listed_date payment_method scraped_at".split())
a=a.dropna(subset=["listing_id"]); a["src"]="https://www.kaggle.com/datasets/waddahali/real-estate-listings#"+a.internal_id.astype("int64").astype(str)
a["date"]=pd.to_datetime(a.listed_date,utc=True).dt.date.astype(str); a["got"]="2026-03-04"; a["pay"]=a.payment_method; a["deal"]=a.category.map({"buy":"sale","rent":"rent"}); a["id"]=a.internal_id.astype("int64").astype(str)
geo=a.groupby("location_full")[["lat","lon"]].first()
g=pd.read_csv(zipfile.ZipFile("egyptian-real-estate-listings/a.zip").open("egypt_real_estate_listings.csv"),low_memory=False,usecols=["url","price","location","type","size","bedrooms","bathrooms","payment_method"])
g=g.rename(columns={"location":"location_full","type":"property_type"}); g["id"]=g.url.str.extract(r"-(\d+)\.html")[0]
g["src"]="https://www.kaggle.com/datasets/hassankhaled21/egyptian-real-estate-listings#"+g.id.astype(str); g["price_egp"]=pd.to_numeric(g.price.astype(str).str.replace(r"[^\d.]","",regex=True),errors="coerce")
g["area_value"]=pd.to_numeric(g["size"].astype(str).str.extract(r"([\d,]+) sqm")[0].str.replace(",",""),errors="coerce"); g["pay"]=g.payment_method.str.lower(); g["deal"]="sale"; g["date"]="2025-08-31"; g["got"]="2025-08-31"
g["town"]=g.location_full.str.split(", ").str[-2]; g=g.join(geo,on="location_full"); g["furnished"]=None
n={}; d=pd.concat([a,g],ignore_index=True); n["read"]=len(d)
def keep(m,why):
    global d; n[why]=int((~m).sum()); d=d[m]
keep(d.town.isin(T),"town outside the mapped list"); keep(d.property_type.isin(K),"land, buildings, bulk or rare types")
keep(~((d.deal=="sale")&(d.pay=="installments")),"instalments only: the price covers years and no plan is given")
d["ppm2"]=d.price_egp/d.area_value; lo=d.deal.map({"sale":5000,"rent":40}); hi=d.deal.map({"sale":600000,"rent":5000})
keep(d.area_value.between(20,3000)&d.ppm2.between(lo,hi),"implausible area or price per m2")
d=d.sort_values("got",ascending=False,kind="stable"); keep(~d.duplicated("id"),"same advert in both files")
num=lambda s:pd.to_numeric(s.astype(str).str.lower().str.replace("studio","0").str.extract(r"(\d+)")[0],errors="coerce")
d["rooms"],d["baths"]=num(d.bedrooms),num(d.bathrooms)
d["pk"]=(np.log(d.price_egp)/0.02).round(); keep(~d.duplicated(["deal","location_full","property_type","rooms","area_value","pk"]),"repeat of the same unit: same place, type, rooms, size and price")
p=d.location_full.str.split(", "); d["compound"]=p.str[0].where(p.str.len()>=3); d["district"]=[x[-3] if len(x)>=4 else (x[0] if len(x)==3 else None) for x in p]
d["district"]=np.where(d.town.map(T).eq("الساحل الشمالي"), d.town+" - "+d.district.fillna(""), d.district)
o=pd.DataFrame(dict(source_url=d.src,collected_at=d.got,listing_date=d.date,deal_type=d.deal,price_basis="asking",price_egp=d.price_egp,payment_type="cash",use_type="residential",subtype=d.property_type.map(K),area_m2=d.area_value,rooms=d.rooms,bathrooms=d.baths,city=d.town.map(T),district=d.district,compound=d.compound,lat=d.lat,lon=d.lon,furnished=d.furnished.str.lower()))
o.to_csv(OUT,index=False,encoding="utf-8-sig"); n["kept"]=len(o); print(n); print(o.groupby("deal_type").size(), o.city.value_counts().to_dict()); print(o.sample(5,random_state=1).T); print(o.lat.isna().sum(), o.isna().sum().to_dict()); print(o.groupby(["deal_type","collected_at"]).apply(lambda x:(x.price_egp/x.area_m2).median()))
c=d.dropna(subset=["lat"]).groupby(d.town.map(T))[["lat","lon"]].median().round(3); print(c.loc[[x for x in c.index if x in("مدينتي","المعادي","مدينة المستقبل","العين السخنة","الساحل الشمالي","المقطم","هليوبوليس الجديدة","النزهة","حدائق الأهرام","مدينة نور","الهرم","العجوزة","جاردن سيتي","رأس سدر","العبور الجديدة","وسط البلد")]])
