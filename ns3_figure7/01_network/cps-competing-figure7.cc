// CPS Figure 7 - new competing-traffic pilot, NOT the historical experiment.
// Seven existing nodes; fixed useful telemetry, additional traffic on the same MACs.
// Target: ns-3.46.1 + SignetLabDEI lorawan v0.3.5.
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/mobility-module.h"
#include "ns3/propagation-module.h"
#include "ns3/lorawan-module.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>
using namespace ns3;
using namespace ns3::lorawan;

struct Record {
    unsigned zone, seq;
    bool telemetry;
    double generated, tx = -1, rx = -1;
};
static std::map<uint64_t, Record> records;
static std::array<unsigned, 7> seq{};
static std::array<unsigned, 7> sf{};
static unsigned unknownRx = 0;
static bool backgroundEnabled = true;
static constexpr std::array<unsigned,5> loads{1,2,5,10,30};

static unsigned LoadAt(double t, double duration) {
    const auto k = std::min(4u, static_cast<unsigned>(std::max(0.0, t) / (duration/5.0)));
    return backgroundEnabled ? loads[k] : 1u;
}

// All messages share the existing node MAC. Only TELEMETRY refreshes soil state.
static void Generate(Ptr<EndDeviceLorawanMac> mac, unsigned zone, bool telemetry) {
    Ptr<Packet> packet = Create<Packet>(16);
    records.emplace(packet->GetUid(), Record{zone, seq[zone]++, telemetry, Simulator::Now().GetSeconds()});
    mac->Send(packet);
}
static void Transmitted(Ptr<const Packet> packet) {
    auto it = records.find(packet->GetUid());
    if (it != records.end() && it->second.tx < 0)
        it->second.tx = Simulator::Now().GetSeconds();
}
// Receive at the gateway MAC/NetDevice boundary; no simulated server backhaul.
static bool GatewayReceive(Ptr<NetDevice>, Ptr<const Packet> packet, uint16_t, const Address&) {
    auto it = records.find(packet->GetUid());
    if (it == records.end()) ++unknownRx;
    else if (it->second.rx < 0) it->second.rx = Simulator::Now().GetSeconds();
    return true;
}

int main(int argc, char** argv) {
    unsigned seed = 1;
    double basePeriod = 0, duration = 3600, referenceLoss = 0;
    double decisionPeriod = 0, maxAge = 0;
    std::string prefix = "competing", sfList = "";
    CommandLine cmd;
    cmd.AddValue("backgroundEnabled", "Enable progressive competing traffic (0 or 1)", backgroundEnabled);
    cmd.AddValue("seed", "RNG seed (1-10)", seed);
    cmd.AddValue("basePeriod", "Required nominal 1x sensing interval (s)", basePeriod);
    cmd.AddValue("referenceLoss", "Required reference path loss at 1 m (dB)", referenceLoss);
    cmd.AddValue("duration", "Generation and observation horizon (s)", duration);
    cmd.AddValue("decisionPeriod", "Optional decision sampling interval (s)", decisionPeriod);
    cmd.AddValue("maxAge", "Optional maximum admissible AoI (s)", maxAge);
    cmd.AddValue("sfList", "Optional seven SFs as digits separated by commas, e.g. 7,7,8,8,9,9,10", sfList);
    cmd.AddValue("prefix", "Output filename prefix", prefix);
    cmd.Parse(argc, argv);
    NS_ABORT_MSG_IF(!(basePeriod > 0 && referenceLoss > 0 && duration > 0),
                    "Specify positive --basePeriod, --referenceLoss and duration");
    NS_ABORT_MSG_IF(seed < 1 || seed > 10, "Invalid seed");
    NS_ABORT_MSG_IF(decisionPeriod < 0 || maxAge < 0 || ((decisionPeriod>0)!=(maxAge>0)),
                    "Specify both decisionPeriod and maxAge, or neither");
    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(1);
    const double interval = basePeriod / loads.back();
    NS_ABORT_MSG_IF(interval < 0.001, "Interval must be at least 1 ms");
    Ptr<LogDistancePropagationLossModel> loss = CreateObject<LogDistancePropagationLossModel>();
    loss->SetPathLossExponent(2.7);
    loss->SetReference(1.0, referenceLoss);
    Ptr<CorrelatedShadowingPropagationLossModel> shadow = CreateObject<CorrelatedShadowingPropagationLossModel>();
    loss->SetNext(shadow);
    Ptr<LoraChannel> channel = CreateObject<LoraChannel>(loss, CreateObject<ConstantSpeedPropagationDelayModel>());
    NodeContainer ed, gw;
    ed.Create(7); gw.Create(1);
    Ptr<ListPositionAllocator> positions = CreateObject<ListPositionAllocator>();
    for (const auto& p : std::array<Vector,8>{Vector(-17.41,-330.55,1), Vector(19.94,146.59,1),
        Vector(85.91,-107.33,1), Vector(-176.01,-81.83,1), Vector(142.84,-160.90,1),
        Vector(-133.47,23.96,1), Vector(-158.74,-328.83,1), Vector(0,0,12)}) positions->Add(p);
    MobilityHelper mobility;
    mobility.SetPositionAllocator(positions);
    mobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mobility.Install(ed); mobility.Install(gw);
    LoraPhyHelper phy;
    phy.SetChannel(channel);
    LorawanMacHelper mac;
    mac.SetRegion(LorawanMacHelper::EU); // default uplink channels 868.1/868.3/868.5 MHz, 1% sub-band
    mac.SetAddressGenerator(CreateObject<LoraDeviceAddressGenerator>(54, 1864));
    LoraHelper helper;
    phy.SetDeviceType(LoraPhyHelper::ED); mac.SetDeviceType(LorawanMacHelper::ED_A);
    helper.Install(phy, mac, ed);
    phy.SetDeviceType(LoraPhyHelper::GW); mac.SetDeviceType(LorawanMacHelper::GW);
    helper.Install(phy, mac, gw);
    gw.Get(0)->GetDevice(0)->SetReceiveCallback(MakeCallback(&GatewayReceive));
    // Default SF assignment based on link budget; not guaranteed to populate all six SFs.
    std::vector<int> requestedSf;
    if (sfList.empty()) LorawanMacHelper::SetSpreadingFactorsUp(ed, gw, channel);
    else {
        std::size_t start = 0;
        while (true) {
            auto end = sfList.find(',', start);
            auto token = sfList.substr(start, end == std::string::npos ? end : end-start);
            int value = std::stoi(token);
            NS_ABORT_MSG_IF(value<7 || value>12, "SF must be between 7 and 12");
            requestedSf.push_back(value);
            if (end == std::string::npos) break;
            start = end+1;
        }
        NS_ABORT_MSG_IF(requestedSf.size()!=7, "Exactly seven SFs required");
    }
    auto offset = CreateObject<UniformRandomVariable>();
    offset->SetStream(1000);
    auto backgroundOffset = CreateObject<UniformRandomVariable>();
    backgroundOffset->SetStream(1001);
    std::string stem = prefix + "_S" + std::to_string(seed);
    std::ofstream phases(stem+"_phases.csv");
    NS_ABORT_MSG_IF(!phases, "Cannot open phase output");
    phases << "seed,load,start_s,end_s,telemetry_interval_s,background_interval_s\n" << std::setprecision(12);
    for(unsigned k=0; k<loads.size(); ++k) {
        const unsigned load = backgroundEnabled ? loads[k] : 1u;
        phases << seed << ',' << load << ',' << duration*k/5.0 << ','
               << duration*(k+1)/5.0 << ',' << basePeriod << ',';
        if(load>1) phases << basePeriod/(load-1);
        phases << '\n';
    }
    phases.close();
    std::ofstream config(stem+"_config.csv");
    NS_ABORT_MSG_IF(!config, "Cannot open configuration output");
    config << "seed,zone,sf,dr,tx_dbm,bandwidth_hz,base_period_s,reference_loss_db,offset_s,duration_s,decision_period_s,max_age_s\n";
    config << std::setprecision(12);
    for (unsigned z=0; z<7; ++z) {
        auto device = DynamicCast<LoraNetDevice>(ed.Get(z)->GetDevice(0));
        auto m = DynamicCast<EndDeviceLorawanMac>(device->GetMac());
        m->SetMType(LorawanMacHeader::UNCONFIRMED_DATA_UP);
        m->SetUplinkAdrBit(false);
        m->SetMaxNumberOfTransmissions(1);
        m->SetTransmissionPowerDbm(14.0);
        if (!requestedSf.empty()) m->SetDataRate(12-requestedSf[z]);
        sf[z] = m->GetSfFromDataRate(m->GetDataRate());
        NS_ABORT_MSG_IF(!m->TraceConnectWithoutContext("SentNewPacket", MakeCallback(&Transmitted)), "MAC trace unavailable");
        double t0=offset->GetValue(0,5);
        config << seed << ',' << z << ',' << sf[z] << ',' << unsigned(m->GetDataRate()) << ',' << m->GetTransmissionPowerDbm() << ',' << m->GetBandwidthFromDataRate(m->GetDataRate()) << ',' << basePeriod << ',' << referenceLoss << ',' << t0 << ',' << duration << ',' << decisionPeriod << ',' << maxAge << '\n';
        for (double t=t0; t<duration; t+=basePeriod)
            Simulator::Schedule(Seconds(t), &Generate, m, z, true);
        if(backgroundEnabled) {
            for(unsigned k=1; k<loads.size(); ++k) {
                const double start = duration*k/5.0;
                const double end = duration*(k+1)/5.0;
                const double period = basePeriod/(loads[k]-1);
                const double first = start + backgroundOffset->GetValue(0,period);
                for(double t=first; t<end; t+=period)
                    Simulator::Schedule(Seconds(t), &Generate, m, z, false);
            }
        }
    }
    Simulator::Stop(Seconds(duration));
    Simulator::Run();
    NS_ABORT_MSG_IF(unknownRx != 0, "Unmatched receive packets: inspect UID tracing");
    std::ofstream packets(stem+"_packets.csv"), summary(stem+"_summary.csv");
    NS_ABORT_MSG_IF(!packets || !summary, "Cannot open output");
    packets << std::setprecision(12);
    summary << std::setprecision(12);
    packets << "seed,generated_load,zone,seq,uid,sf,generated_s,tx_s,rx_s,received,latency_s,traffic_type\n";
    summary << "seed,zone,sf,generated,transmitted,received,pdr_generated,pdr_transmitted,mean_latency_s,goodput_bps,decision_count,dar_freshness_proxy\n";
    for (const auto& [uid,r]: records) {
        packets << seed << ',' << LoadAt(r.generated,duration) << ',' << r.zone << ',' << r.seq << ',' << uid << ',' << sf[r.zone] << ',' << r.generated << ',';
        if(r.tx>=0) packets << r.tx;
        packets << ','; if(r.rx>=0) packets << r.rx;
        packets << ',' << (r.rx>=0) << ','; if(r.rx>=0) packets << r.rx-r.generated;
        packets << ',' << (r.telemetry ? "TELEMETRY" : "BACKGROUND") << '\n';
    }
    // Summary and optional decision proxy cover TELEMETRY only.
    std::ofstream decisions;
    if(decisionPeriod>0) {
        decisions.open(stem+"_decisions.csv");
        NS_ABORT_MSG_IF(!decisions, "Cannot open decision output");
        decisions << std::setprecision(12) << "seed,decision_load,zone,time_s,aoi_s,available_proxy\n";
    }
    for(unsigned z=0; z<7; ++z) {
        unsigned n=0, tx=0, rx=0, epochs=0, available=0;
        double latency=0;
        std::vector<Record> arrivals;
        for(const auto& [uid,r]:records) if(r.zone==z && r.telemetry) {
            ++n; if(r.tx>=0) ++tx;
            if(r.rx>=0) {++rx; latency+=r.rx-r.generated; arrivals.push_back(r);}
        }
        NS_ABORT_MSG_IF(rx>tx || tx>n, "Inconsistent counts");
        std::sort(arrivals.begin(), arrivals.end(), [](const Record& a,const Record& b){return a.rx<b.rx;});
        if(decisionPeriod>0) {
            std::size_t i=0; double freshest=-1;
            for(unsigned k=1; k*decisionPeriod<duration; ++k) {
                double t=k*decisionPeriod;
                while(i<arrivals.size() && arrivals[i].rx<=t) {freshest=std::max(freshest,arrivals[i].generated); ++i;}
                bool valid=freshest>=0 && t-freshest<=maxAge;
                ++epochs; available+=valid;
                decisions << seed << ',' << LoadAt(t,duration) << ',' << z << ',' << t << ',';
                if(freshest>=0) decisions << t-freshest;
                decisions << ',' << valid << '\n';
            }
        }
        summary << seed << ',' << z << ',' << sf[z] << ',' << n << ',' << tx << ',' << rx << ',';
        if(n) summary << double(rx)/n;
        summary << ','; if(tx) summary << double(rx)/tx;
        summary << ','; if(rx) summary << latency/rx;
        summary << ',' << rx*16.0*8.0/duration << ',' << epochs << ',';
        if(epochs) summary << double(available)/epochs;
        summary << '\n';
    }
    Simulator::Destroy();
    std::cout << "Wrote " << stem << " CSV files\n";
    return 0;
}
