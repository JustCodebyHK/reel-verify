import 'dart:async';
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:share_handler/share_handler.dart';

void main() => runApp(const ReelVerifierApp());

class ReelVerifierApp extends StatelessWidget {
  const ReelVerifierApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Reel Authenticity Verifier',
      theme: ThemeData.dark(useMaterial3: true),
      home: const VerifierHomeScreen(),
    );
  }
}

class VerifierHomeScreen extends StatefulWidget {
  const VerifierHomeScreen({super.key});

  @override
  State<VerifierHomeScreen> createState() => _VerifierHomeScreenState();
}

class _VerifierHomeScreenState extends State<VerifierHomeScreen> {
  // Replace with LAN IP or Cloudflare Tunnel URL (e.g., https://xyz.trycloudflare.com)
  // For local testing, use localhost. For LAN testing, use your machine's LAN IP.
  static const String backendBaseUrl = 'http://localhost:8000';

  late StreamSubscription _intentSub;
  final TextEditingController _urlController = TextEditingController();
  bool _loading = false;
  String? _error;
  Map<String, dynamic>? _report;

  @override
  void initState() {
    super.initState();
    _initShareIntent();
  }

  Future<void> _initShareIntent() async {
    final handler = ShareHandlerPlatform.instance;
    final initial = await handler.getInitialSharedMedia();
    if (initial?.content != null) {
      _processSharedPayload(initial!.content!);
    }
    _intentSub = handler.sharedMediaStream.listen((SharedMedia media) {
      if (media.content != null) {
        _processSharedPayload(media.content!);
      }
    });
  }

  void _processSharedPayload(String rawText) {
    final regex = RegExp(r'https?://(www\.)?instagram\.com/(reel|reels|p)/[^\s\?]+');
    final match = regex.firstMatch(rawText);
    if (match != null) {
      final cleanUrl = match.group(0)!;
      _urlController.text = cleanUrl;
      _verifyReel(cleanUrl);
    }
  }

  Future<void> _verifyReel(String url) async {
    setState(() {
      _loading = true;
      _error = null;
      _report = null;
    });

    try {
      final res = await http.post(
        Uri.parse('$backendBaseUrl/verify-reel'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({'url': url}),
      );
      if (res.statusCode == 200) {
        setState(() => _report = jsonDecode(res.body) as Map<String, dynamic>);
      } else {
        setState(() => _error = 'Server error (${res.statusCode}): ${res.body}');
      }
    } catch (e) {
      setState(() => _error = 'Connection failed: $e');
    } finally {
      setState(() => _loading = false);
    }
  }

  @override
  void dispose() {
    _intentSub.cancel();
    _urlController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Reel Authenticity Verifier')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: ListView(
          children: [
            TextField(
              controller: _urlController,
              decoration: InputDecoration(
                labelText: 'Instagram Reel URL',
                hintText: 'Share a Reel from Instagram or paste URL',
                suffixIcon: IconButton(
                  icon: const Icon(Icons.verified_user),
                  onPressed: () => _verifyReel(_urlController.text.trim()),
                ),
              ),
            ),
            const SizedBox(height: 16),
            if (_loading) const Center(child: CircularProgressIndicator()),
            if (_error != null)
              Text(_error!, style: const TextStyle(color: Colors.redAccent)),
            if (_report != null) _buildReportCard(_report!),
          ],
        ),
      ),
    );
  }

  Widget _buildReportCard(Map<String, dynamic> report) {
    final score = (report['ai_visual_fake_score'] as num).toDouble();
    final verdict = report['visual_verdict'] as String;
    final findings = report['vlm_findings'] as Map<String, dynamic>;
    final claims = (report['fact_checks'] as List<dynamic>?) ?? [];

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Visual AI Risk: ${(score * 100).toStringAsFixed(1)}%',
                style: Theme.of(context).textTheme.titleMedium),
            Text(verdict),
            const Divider(),
            Text('Summary', style: Theme.of(context).textTheme.titleSmall),
            Text(findings['summary'] ?? ''),
            const SizedBox(height: 12),
            Text('Audio-Visual Consistency',
                style: Theme.of(context).textTheme.titleSmall),
            Text(findings['audio_visual_consistency'] ?? 'N/A'),
            if (claims.isNotEmpty) ...[
              const Divider(),
              Text('Extracted Claims',
                  style: Theme.of(context).textTheme.titleSmall),
              ...claims.map((c) => ListTile(
                    dense: true,
                    contentPadding: EdgeInsets.zero,
                    title: Text(c['claim'] ?? ''),
                    subtitle: Text(c['status'] ?? 'Unverified'),
                  )),
            ],
          ],
        ),
      ),
    );
  }
}