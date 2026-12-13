// BMv2 simple_switch_grpc, P4_16. widths.p4 is generated from the bit configuration.
#include <core.p4>
#include <v1model.p4>
#include <widths.p4>

const bit<9> CPU_PORT = 255;
const bit<9> CLASSIFIER_UPLINK = 5;

header ethernet_t {
    bit<48> dstAddr;
    bit<48> srcAddr;
    bit<16> etherType;
}

header ipv4_t {
    bit<4>  version;
    bit<4>  ihl;
    bit<6>  dscp;
    bit<2>  ecn;
    bit<16> totalLen;
    bit<16> identification;
    bit<3>  flags;
    bit<13> fragOffset;
    bit<8>  ttl;
    bit<8>  protocol;
    bit<16> hdrChecksum;
    bit<32> srcAddr;
    bit<32> dstAddr;
}

header options_t { varbit<320> data; }
header ports_t { bit<16> srcPort; bit<16> dstPort; }

// Parse only through the window. TCP checksum, urgent pointer and options stay
// in the payload. A short first fragment may contain just the ports.
header tcp_t {
    bit<32> seqNo;
    bit<32> ackNo;
    bit<8>  offsetReservedNS;
    bit<8>  flags;
    bit<16> window;
}
header udp_t { bit<16> len; bit<16> checksum; }
header icmp_t { bit<8> type; bit<8> code; bit<16> checksum; }

struct headers_t {
    ethernet_t ethernet;
    ipv4_t ipv4;
    options_t options;
    ports_t ports;
    tcp_t tcp;
    udp_t udp;
    icmp_t icmp;
}

struct meta_t {
    bit<16> sport;
    bit<16> dport;
    bit<B_PKT_LEN>   q_pkt_len;
    bit<B_PROTO>     q_proto;
    bit<B_SPORT>     q_sport;
    bit<B_DPORT>     q_dport;
    bit<B_TCP_FLAGS> q_tcp_flags;
    bit<B_TTL>       q_ttl;
    bit<B_TCP_WIN>   q_tcp_win;
    bit<8> code_pkt_len;
    bit<8> code_proto;
    bit<8> code_sport;
    bit<8> code_dport;
    bit<8> code_tcp_flags;
    bit<8> code_ttl;
    bit<8> code_tcp_win;
    bit<8> class_id;
    bit<1> marked;
    bit<16> old_sum;
    bit<16> inverted_word;
}

parser ParserImpl(packet_in pkt, out headers_t hdr, inout meta_t meta,
                  inout standard_metadata_t sm) {
    bit<16> l4_bytes;

    state start {
        pkt.extract(hdr.ethernet);
        transition select(hdr.ethernet.etherType) {
            0x0800: parse_ipv4;
            default: accept;
        }
    }

    state parse_ipv4 {
        pkt.extract(hdr.ipv4);
        verify(hdr.ipv4.version == 4 && hdr.ipv4.ihl >= 5, error.HeaderTooShort);
        verify(hdr.ipv4.totalLen >= ((bit<16>) hdr.ipv4.ihl << 2), error.HeaderTooShort);
        l4_bytes = hdr.ipv4.totalLen - ((bit<16>) hdr.ipv4.ihl << 2);
        transition select(hdr.ipv4.ihl) {
            5: dispatch_l4;
            default: parse_options;
        }
    }

    state parse_options {
        pkt.extract(hdr.options, (bit<32>) (hdr.ipv4.ihl - 5) << 5);
        transition dispatch_l4;
    }

    state dispatch_l4 {
        // Non-first fragments never have a transport header. Use totalLen
        // so Ethernet padding can't be mistaken for transport fields.
        transition select(hdr.ipv4.fragOffset, hdr.ipv4.protocol, l4_bytes) {
            (0, 6,  4 .. 65535): parse_ports;
            (0, 17, 8 .. 65535): parse_ports;
            (0, 1,  4 .. 65535): parse_icmp;
            default: accept;
        }
    }

    state parse_ports {
        pkt.extract(hdr.ports);
        transition select(hdr.ipv4.protocol, l4_bytes) {
            (6, 16 .. 65535): parse_tcp;
            (17, _): parse_udp;
            default: accept;
        }
    }
    state parse_tcp { pkt.extract(hdr.tcp); transition accept; }
    state parse_udp { pkt.extract(hdr.udp); transition accept; }
    state parse_icmp { pkt.extract(hdr.icmp); transition accept; }
}

control VerifyChecksumImpl(inout headers_t hdr, inout meta_t meta) {
    apply { }
}

control IngressImpl(inout headers_t hdr, inout meta_t meta, inout standard_metadata_t sm) {
    // The harness assigns a distinct IPv4 ID to each trial. A delayed
    // packet from the preceding trial cannot satisfy the next read.
    counter(4096, CounterType.packets) drops;

    action set_port(bit<9> port) { sm.egress_spec = port; }
    action l2_miss() { mark_to_drop(sm); }
    table tbl_l2 {
        key = { hdr.ethernet.dstAddr: exact; }
        actions = { set_port; l2_miss; }
        size = 256;
        default_action = l2_miss();
    }

    action act_forward() { } // retain the L2 port
    action act_drop() {
        drops.count((bit<32>) hdr.ipv4.identification[11:0]);
        mark_to_drop(sm);
    }
    action act_to_cpu() { sm.egress_spec = CPU_PORT; }
    action act_mark(bit<6> dscp) {
        // RFC 1624: save ~HC and ~m for the one changed 16-bit word.
        // This also covers IPv4 headers with arbitrary options.
        meta.old_sum = ~hdr.ipv4.hdrChecksum;
        meta.inverted_word = ~(hdr.ipv4.version ++ hdr.ipv4.ihl ++ hdr.ipv4.dscp ++ hdr.ipv4.ecn);
        hdr.ipv4.dscp = dscp;
        meta.marked = 1;
    }

    // In controller mode the loader changes the miss action to act_to_cpu.
    // Flow keys must retain full precision regardless of model widths.
    table tbl_flow {
        key = {
            hdr.ipv4.srcAddr: exact;
            hdr.ipv4.dstAddr: exact;
            hdr.ipv4.protocol: exact;
            meta.sport: exact;
            meta.dport: exact;
        }
        actions = { act_drop; act_forward; act_to_cpu; NoAction; }
        size = 4096;
        default_action = NoAction();
    }

    action set_code_pkt_len(bit<8> code) { meta.code_pkt_len = code; }
    table tbl_pkt_len {
        key = { meta.q_pkt_len: ternary; }
        actions = { set_code_pkt_len; }
        size = 1024;
        default_action = set_code_pkt_len(0);
    }

    action set_code_proto(bit<8> code) { meta.code_proto = code; }
    table tbl_proto {
        key = { meta.q_proto: ternary; }
        actions = { set_code_proto; }
        size = 1024;
        default_action = set_code_proto(0);
    }

    action set_code_sport(bit<8> code) { meta.code_sport = code; }
    table tbl_sport {
        key = { meta.q_sport: ternary; }
        actions = { set_code_sport; }
        size = 1024;
        default_action = set_code_sport(0);
    }

    action set_code_dport(bit<8> code) { meta.code_dport = code; }
    table tbl_dport {
        key = { meta.q_dport: ternary; }
        actions = { set_code_dport; }
        size = 1024;
        default_action = set_code_dport(0);
    }

    action set_code_tcp_flags(bit<8> code) { meta.code_tcp_flags = code; }
    table tbl_tcp_flags {
        key = { meta.q_tcp_flags: ternary; }
        actions = { set_code_tcp_flags; }
        size = 1024;
        default_action = set_code_tcp_flags(0);
    }

    action set_code_ttl(bit<8> code) { meta.code_ttl = code; }
    table tbl_ttl {
        key = { meta.q_ttl: ternary; }
        actions = { set_code_ttl; }
        size = 1024;
        default_action = set_code_ttl(0);
    }

    action set_code_tcp_win(bit<8> code) { meta.code_tcp_win = code; }
    table tbl_tcp_win {
        key = { meta.q_tcp_win: ternary; }
        actions = { set_code_tcp_win; }
        size = 1024;
        default_action = set_code_tcp_win(0);
    }

    action set_class(bit<8> class_id) { meta.class_id = class_id; }
    table tbl_decision {
        key = {
            meta.code_pkt_len: ternary;
            meta.code_proto: ternary;
            meta.code_sport: ternary;
            meta.code_dport: ternary;
            meta.code_tcp_flags: ternary;
            meta.code_ttl: ternary;
            meta.code_tcp_win: ternary;
        }
        actions = { set_class; }
        size = 4096;
        default_action = set_class(0);
    }

    table tbl_policy {
        key = { meta.class_id: exact; }
        actions = { act_forward; act_drop; act_mark; act_to_cpu; }
        size = 256;
        default_action = act_forward();
    }

    apply {
        meta.marked = 0;
        if (sm.parser_error != error.NoError) {
            mark_to_drop(sm);
            exit;
        }
        tbl_l2.apply();
        // Only s1 has port 5. A controller PacketOut is an Ethernet frame
        // entering on the CPU port and must never get punted a second time.
        if (hdr.ipv4.isValid() && sm.egress_spec == CLASSIFIER_UPLINK &&
            sm.ingress_port != CPU_PORT) {
            meta.sport = 0;
            meta.dport = 0;
            if (hdr.ports.isValid()) {
                meta.sport = hdr.ports.srcPort;
                meta.dport = hdr.ports.dstPort;
            }
            switch (tbl_flow.apply().action_run) {
                NoAction: {
                    meta.q_pkt_len = hdr.ipv4.totalLen[15:16 - B_PKT_LEN];
                    meta.q_proto = hdr.ipv4.protocol[7:8 - B_PROTO];
                    meta.q_sport = meta.sport[15:16 - B_SPORT];
                    meta.q_dport = meta.dport[15:16 - B_DPORT];
                    meta.q_ttl = hdr.ipv4.ttl[7:8 - B_TTL];
                    meta.q_tcp_flags = 0;
                    meta.q_tcp_win = 0;
                    if (hdr.tcp.isValid()) {
                        meta.q_tcp_flags = hdr.tcp.flags;
                        meta.q_tcp_win = hdr.tcp.window[15:16 - B_TCP_WIN];
                    }
                    tbl_pkt_len.apply();
                    tbl_proto.apply();
                    tbl_sport.apply();
                    tbl_dport.apply();
                    tbl_tcp_flags.apply();
                    tbl_ttl.apply();
                    tbl_tcp_win.apply();
                    tbl_decision.apply();
                    tbl_policy.apply();
                }
                default: { }
            }
        }
    }
}

control EgressImpl(inout headers_t hdr, inout meta_t meta, inout standard_metadata_t sm) {
    apply { }
}

control ComputeChecksumImpl(inout headers_t hdr, inout meta_t meta) {
    apply {
        update_checksum(meta.marked == 1,
            { meta.old_sum, meta.inverted_word, hdr.ipv4.version, hdr.ipv4.ihl,
              hdr.ipv4.dscp, hdr.ipv4.ecn },
            hdr.ipv4.hdrChecksum, HashAlgorithm.csum16);
    }
}

control DeparserImpl(packet_out pkt, in headers_t hdr) {
    apply { pkt.emit(hdr); }
}

V1Switch(ParserImpl(), VerifyChecksumImpl(), IngressImpl(), EgressImpl(),
         ComputeChecksumImpl(), DeparserImpl()) main;
