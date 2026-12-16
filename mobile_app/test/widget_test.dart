import 'package:flutter_test/flutter_test.dart';
import 'package:reel_verifier/main.dart';

void main() {
  testWidgets('renders the reel verifier screen', (WidgetTester tester) async {
    await tester.pumpWidget(const ReelVerifierApp());

    expect(find.text('Reel Authenticity Verifier'), findsOneWidget);
    expect(find.text('Instagram Reel URL'), findsOneWidget);
  });
}
