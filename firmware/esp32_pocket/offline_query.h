#pragma once
// Portable, grounded race-book reasoning. No network, model-generated facts,
// or wagering side effects. Reader performs bounded sequential passes.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>
#include <cctype>
#include <cstdio>

namespace pocket_ai {
using std::string;
inline string normalize(const string &s) {
  string out, word;
  auto flush = [&]() {
    if (word.empty()) return;
    if (word == "signall" || word == "singal" || word == "signals") word = "signal";
    if (word == "strongst" || word == "stongest") word = "strongest";
    if (word == "jocky" || word == "jockies") word = "jockey";
    if (!out.empty()) out += ' ';
    out += word; word.clear();
  };
  for (unsigned char c : s) { if (std::isalnum(c) || c >= 128) word += (char)std::tolower(c); else flush(); }
  flush(); return out;
}
inline bool has(const string &s, const string &term) { return (" " + s + " ").find(" " + term + " ") != string::npos; }
inline bool any(const string &s, std::initializer_list<const char*> terms) { for (auto t:terms) if(has(s,t)) return true; return false; }
inline std::vector<string> split(const string &s, char delim='|') {
  std::vector<string> out; size_t start=0;
  for (;;) { size_t end=s.find(delim,start); out.push_back(s.substr(start,end-start)); if(end==string::npos) break; start=end+1; }
  return out;
}
inline double number(const string &s) {
  char *end=nullptr; double n=std::strtod(s.c_str(), &end);
  if (s.empty() || end==s.c_str() || (*end && string(end)!="%") || !std::isfinite(n)) return std::nan("");
  return n;
}

struct Intent {
  string q, signal, country, metric="probability";
  int race=0, limit=1;
  bool selection=false, allDay=false, definition=false, details=false, field=false, meetings=false;
};
inline Intent parse(const string &question) {
  Intent i; i.q=normalize(question); const string &q=i.q;
  bool rank=any(q,{"strongest","best","highest","top","leading","standout","most likely","winner","pick","picks","selection","select"});
  i.definition=any(q,{"explain","define","meaning","what does"}) || (has(q,"what is") && !rank);
  i.allDay=any(q,{"all day","whole day","entire day","full day","full card","whole card","including completed"});
  if(any(q,{"ew","each way","eachway"})) i.signal="EW";
  else if(any(q,{"long","longshot","longshots","outsider"})) i.signal="LONG";
  else if(any(q,{"odds signal","odds flag","market mover","market movers","firming","firmed","backed","drifting","drifted"})) {i.signal="ODDS";i.metric="movement";}
  else if(has(q,"win") || has(q,"winner")) i.signal="WIN";
  if(any(q,{"edge","value"})) i.metric="edge";
  if(i.signal.empty() && any(q,{"signal","best bet","pick","picks","selection","select"}) && !has(q,"model")) i.signal="WIN";
  if(any(q,{"model","probability","chance","most likely"}) && !has(q,"signal") && !has(q,"flag")) i.signal.clear();
  i.selection=rank || has(q,"signal") || has(q,"flag") || !i.signal.empty();
  i.details=any(q,{"jockey","jockeys","riding","rides","trainer","trains","trained","odds","price","barrier","tell me about","why","compare","versus","vs"});
  i.field=any(q,{"runners","field","who is running","who runs","race card"}) && !rank && !i.selection;
  i.meetings=any(q,{"meetings","where are the races","what races"}) && !i.selection;
  if(any(q,{"nz","new zealand"})) i.country="NZ";
  else if(any(q,{"au","aus","australia","australian"})) i.country="AU";
  else if(any(q,{"hk","hong kong"})) i.country="HK";
  auto words=split(q,' ');
  for(size_t n=0;n<words.size();n++) {
    if(words[n]=="race" && n+1<words.size()) i.race=std::atoi(words[n+1].c_str());
    if(words[n].size()>1 && words[n][0]=='r' && std::isdigit((unsigned char)words[n][1])) i.race=std::atoi(words[n].c_str()+1);
    if(words[n]=="top" && n+1<words.size()) {int count=std::atoi(words[n+1].c_str());if(words[n+1]=="three")count=3;if(words[n+1]=="five")count=5;if(count>0)i.limit=std::min(count,5);}
  }
  return i;
}
struct Context { string today, updated; long long now=0; bool fresh=false, online=false; };
struct Runner { string meeting,race,name,odds,prob,edge,barrier,jockey,trainer,reason,flags,date,open,move,direction; long long starts=0; double score=0; };
inline Runner runner(const std::vector<string>&p) {
  Runner r; if(p.size()<13)return r;
  r.meeting=p[1];r.race=p[2];r.name=p[3];r.odds=p[5];r.prob=p[6];r.edge=p[7];r.barrier=p[9];r.starts=std::atoll(p[10].c_str());r.date=p[12];
  if(p.size()>=15){r.jockey=p[13];r.trainer=p[14];} return r;
}
inline bool same(const Runner&r,const std::vector<string>&p){return p.size()>3&&r.meeting==p[1]&&r.race==p[2]&&r.name==p[3];}
inline string location(const Runner&r){return r.name+" — "+r.meeting+" R"+r.race;}
inline string prefix(const Context&c,const string&date){return string(c.online&&c.fresh?"Saved BETMAN book":"OFFLINE / CACHED BETMAN book")+" · "+date+"\nUpdated: "+(c.updated.empty()?"unknown":c.updated)+"\n";}
inline void unique(std::vector<string>&v,const string&s,size_t max=8){if(std::find(v.begin(),v.end(),s)==v.end()&&v.size()<max)v.push_back(s);}

// Reader(bool reset, string &line): reset rewinds, otherwise returns next line.
template<class Reader> string answer(const string &question, const Context &c, Reader read) {
  Intent i=parse(question);
  std::vector<string> meetings,names,allMeetings; string latest,line;
  read(true,line);
  while(read(false,line)) {
    auto p=split(line); if(p.empty())continue;
    if(p[0]=="R"&&p.size()>=9) {
      if(p[8]>latest)latest=p[8];
      if((i.country.empty()||i.country==p[1]) && (c.today.empty()||c.today==p[8])) unique(allMeetings,p[2],40);
      if(has(i.q,normalize(p[2])))unique(meetings,p[2]);
    }
    if(p[0]=="T"&&p.size()>=13&&has(i.q,normalize(p[3])))unique(names,p[3]);
  }
  if(i.definition && names.empty())return "";
  if(!i.selection&&!i.details&&!i.field&&!i.meetings&&names.empty()&&meetings.empty())return "";
  if(latest.empty())return "No saved race book yet. Connect once and refresh BETMAN; runner questions will then work offline.";
  if(any(i.q,{"tomorrow","yesterday"}))return "Please ask about today's card or a named runner in the saved book. I cannot treat another day's races as today's selections.";
  const string date=c.today.empty()?latest:c.today;
  const string intro=prefix(c,date);
  if(i.meetings){string out=intro+"Meetings in this edition:";for(auto&m:allMeetings)out+="\n• "+m;if(allMeetings.empty())out+=" none for this date.";return out;}
  if(any(i.q,{"result","results","won","scratched","scratches","scratching","scratchings"}) || (has(i.q,"did")&&has(i.q,"win")))
    return intro+"This saved feed does not provide verified results or scratching status. I can show a runner's saved odds, model probability, signals, jockey and trainer, but cannot confirm a result or scratching.";
  if(i.selection && names.empty() && any(i.q,{"jockey","trainer","rider","jockeys","trainers"}))
    return intro+"The saved book has jockey/trainer names, not their performance statistics. Name a runner for its jockey and trainer; I cannot rank people from names alone.";
  if(i.selection && any(i.q,{"wet","heavy","soft","pedigree","distance record","track record"}))
    return intro+"I do not have the historical form needed to rank that specialist angle. I can rank saved WIN/EW signals or model probability, and show the supplied BETMAN reason.";
  if(i.selection && i.signal.empty() && has(i.q,"odds") && i.metric=="probability")
    return intro+"Do you mean strongest odds movement, best model edge, or the saved price of a named runner? Those are different measures.";
  if(i.selection && any(i.q,{"not","except","exclude","quinella","trifecta","first four"}))
    return intro+"Please ask for a WIN, EW, LONG, odds-mover or model ranking without exclusions. I cannot safely apply that selection rule from this question.";
  if(meetings.size()>1)return intro+"Please choose one meeting so I can keep the race scope clear.";
  if(i.race && meetings.empty())return intro+"Which meeting do you mean for Race "+std::to_string(i.race)+"?";
  // An unrecognised explicit location must not silently become an all-meetings answer.
  if(meetings.empty()&&i.country.empty()&&names.empty()&&(has(i.q,"at")||has(i.q,"in"))&&!has(i.q,"in the")&&!has(i.q,"in all"))
    return intro+"I could not match that meeting in the saved book. Ask 'Which meetings are saved?' or use the meeting name shown in the race book.";
  if(i.details&&!i.selection&&!i.field&&names.empty()&&!(i.race&&!meetings.empty()))return intro+"Which runner do you mean? Include its name, or a meeting and race number.";
  if(!names.empty()){i.details=true;i.selection=false;}
  if(!meetings.empty()&&i.race&&!i.selection&&!i.details)i.field=true;
  if(i.field&&(!i.race||meetings.empty()))return intro+"Which meeting and race would you like the full field for?";
  if(i.selection && i.metric=="edge" && !i.signal.empty()) return intro+"Formal "+i.signal+" signals are ranked by model win probability. Ask for the strongest "+i.signal+" signal, or best model edge for a separate model ranking.";
  bool scopedRace=i.race&&!meetings.empty();
  auto scope=[&](const Runner&r,const string&country){return (i.country.empty()||i.country==country)&&(meetings.empty()||r.meeting==meetings[0])&&(!i.race||std::atoi(r.race.c_str())==i.race);};
  std::vector<Runner> chosen; int eligible=0; bool overflow=false;
  // Selection scans signals (formal) or model rows, never substitutes one for the other.
  read(true,line);
  while(read(false,line)) {
    auto p=split(line);if(p.empty())continue;
    Runner r; string country;
    if(i.selection&&i.metric=="movement") {
      if(p[0]!="M"||p.size()<11)continue;
      r.meeting=p[1];r.race=p[2];r.name=p[3];r.odds=p[5];r.open=p[4];r.move=p[6];r.direction=p[7];r.starts=std::atoll(p[8].c_str());r.date=p[10];country=p[9];
    } else if(i.selection&&!i.signal.empty()) {
      if(p[0]!="S"||p.size()<11||p[4]!=i.signal)continue;
      r.meeting=p[1];r.race=p[2];r.name=p[3];r.odds=p[5];r.prob=p[6];r.reason=p[7];r.starts=std::atoll(p[8].c_str());r.date=p[10];r.flags=p[4];country=p[9];
    } else {if(p[0]!="T"||p.size()<13)continue;r=runner(p);country=p[11];}
    if(!scope(r,country))continue;
    if(!names.empty()) {if(std::find(names.begin(),names.end(),r.name)==names.end())continue;}
    else if(r.date!=date)continue;
    if(i.selection) {
      if(!i.allDay&&c.now>0&&(r.starts<=0||r.starts<c.now))continue;
      if(i.metric=="movement") {
        char*end=nullptr;double move=std::strtod(r.move.c_str(),&end);
        if(r.move.empty()||end==r.move.c_str()||(*end&&string(end)!="%")||!std::isfinite(move))continue;
        if(any(i.q,{"drifted","drifting"})&&move<=0)continue;
        if(any(i.q,{"firmed","firming","backed"})&&move>=0)continue;
        r.score=std::fabs(move);
      } else {
        r.score=number(i.metric=="edge"?r.edge:r.prob);
        if(!std::isfinite(r.score)||(i.metric=="probability"&&(r.score<0||r.score>100)))continue;
      }
      eligible++;chosen.push_back(r);std::stable_sort(chosen.begin(),chosen.end(),[](const Runner&a,const Runner&b){if(a.score!=b.score)return a.score>b.score;return a.starts<b.starts;});if(chosen.size()>(size_t)i.limit)chosen.pop_back();
    } else {if(chosen.size()<40)chosen.push_back(r);else overflow=true;}
  }
  // Enrich only candidates, preserving multiple flags and canonical names.
  read(true,line);
  while(read(false,line)) {
    auto p=split(line);if(p.empty())continue;
    for(auto&r:chosen)if(same(r,p)) {
      if(p[0]=="T"&&p.size()>=13){auto t=runner(p);r.prob=t.prob;r.edge=t.edge;r.barrier=t.barrier;r.jockey=t.jockey;r.trainer=t.trainer;}
      if(p[0]=="S"&&p.size()>=11){if(r.flags.find(p[4])==string::npos){if(!r.flags.empty())r.flags+=" / ";r.flags+=p[4];}if(r.reason.empty()||p[4]==i.signal)r.reason=p[7];}
      if(p[0]=="M"&&p.size()>=11){r.open=p[4];r.move=p[6];r.direction=p[7];}
    }
  }
  if(chosen.empty())return intro+"No matching "+(i.signal.empty()?string("runners"):i.signal+" signals")+" in "+(i.allDay?string("today's full card"):string("the requested scope"))+". "+(i.selection?"I have not substituted a model favourite for a formal signal. Try 'best model chance all day' or choose another meeting.":"Check the runner name and edition date.");
  if(!i.selection&&!i.field&&names.size()==1&&chosen.size()>1&&!scopedRace)return intro+"That runner appears in more than one race. Please include the meeting and race number.";
  string out=intro;
  if(c.today.empty())out+="Clock unavailable: using edition date; upcoming/completed status cannot be verified.\n";
  if(i.selection)out+=(i.signal.empty()?string("Model ranking"):i.signal+" signal ranking")+" · "+(i.allDay?"all day (including started races)":"upcoming races")+" · "+(meetings.empty()?"all meetings":meetings[0])+(i.country.empty()?"":" · "+i.country)+"\nRanked by "+(i.metric=="probability"?"model win probability":i.metric=="edge"?"model edge":"absolute odds movement")+"; "+std::to_string(eligible)+" matching candidates.\n";
  if(i.field)out+=meetings[0]+" R"+std::to_string(i.race)+" · "+std::to_string(chosen.size())+" runners\n";
  for(size_t n=0;n<chosen.size();n++){
    auto&r=chosen[n];out+="\n"+std::to_string(n+1)+". "+location(r);
    if(c.now>0&&r.starts>0&&r.starts<c.now)out+=" [already started; not an upcoming selection]";
    if(!r.odds.empty())out+="\nSaved odds $"+r.odds;
    if(!r.prob.empty())out+=" · model "+r.prob+"%";
    if(!r.edge.empty())out+=" · edge "+r.edge;
    if(!r.flags.empty())out+="\nFlags: "+r.flags;
    if(!i.field){out+="\nJockey: "+(r.jockey.empty()?"Not supplied":r.jockey)+" · Trainer: "+(r.trainer.empty()?"Not supplied":r.trainer);if(!r.barrier.empty())out+=" · Barrier "+r.barrier;}
    if(!r.move.empty())out+="\nOdds movement: "+r.move+"%"+(r.open.empty()?"":" from $"+r.open)+" ("+r.direction+")";
    if(!r.reason.empty()&&!i.field)out+="\nBETMAN reason: "+r.reason;
  }
  if(overflow)out+="\nResult limit reached; narrow the question to a meeting/race.";
  if(!c.fresh||!c.online)out+="\nCached analysis only: prices, scratchings and results may have changed.";
  return out;
}
} // namespace pocket_ai
